#include <boundary_condition_tools.h>
#include <deal.II/base/function_parser.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/vector.h>
#include <deal.II/physics/transformations.h>

#include <array>
#include <cmath>
#include <functional>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../tests.h"

// Note: this test was mostly AI-generated, but was reviewed, edited and tested.

// This test compares three ways of building the normal flux constraints at the
// corners and edges where slip (velocity) or slip (mesh position) walls
// meet:
//
//  - all walls: a single deal.II call with all wall ids (behaviour before the
//               fix). deal.II averages the normals of walls that belong to
//               different cells. At the interface of e.g. two slip conditions,
//               this yields a relation on the vector components
//               instead of setting these to zero.
//
//  - per wall:  one deal.II call per wall into the same constraints. deal.II
//               skips a line whose pivot is already constrained, so a second
//               slip constraint will be silently ignored.
//
//  - fix:       The current implementation of
//  BoundaryConditions::apply_*_boundary_conditions.
//               When adding a flux condition, the function looks for existing
//               constraints and substitute the new one into it, resolving
//               chains if needed. It never creates any cycle, as the pivot
//               is chosen among free DoFs.
//
// For each corner or edge node, the table reports the number of free vector
// components, the largest residual of the exact wall equations n_k.(u - g_k)
// after distributing a constant vector, and the largest constraint weight.
//
// Debug and release give the same table: none of deal.II's debug-only checks
// fire on these geometries, and cycles in the constraints are detected here
// (see has_cycle) rather than in close(), which checks them only in debug.

// All geometries start from the reference L-shaped domain of hyper_L, then
// apply q = A p + t (see linear_map). The drawings omit the translation t.
// Normals n are outward, i.e. they point into the removed region, and
// "pivot" is the component deal.II picks when it treats each wall on its own.
//
// Reference, 2D:
//
//        y
//      1 +-------+
//        |       |
//        |       | 10       removed
//        |       |
//      0 |       *-------+
//        |          11   |
//        |               |
//     -1 +---------------+ x
//       -1       0       1
//
//   Wall 10 (x = 0) and wall 11 (y = 0) are faces of two different cells, so
//   a single deal.II call averages their normals at the corner *.
//   reverse_order swaps the two ids.
//
// Reference, 3D, looking into the corner from the removed octant [0,1]^3:
//
//                   z
//                   |
//                   + (0,0,1): edge node, checked with two walls
//         11        |        10
//       (y = 0)     |      (x = 0)
//                   |
//                   * (0,0,0): corner node
//                 /   \
//               /  12   \
//             /  (z = 0)  \
//            x             y
//
//   With two walls only 10 and 11 are slip, and they share the edge along z.
//   With three walls, 12 is also slip and all three meet at the corner.
//
// orthogonal: A = I. The drawings above, as is.
//   n10 = (1, 0, 0) pivot x, n11 = (0, 1, 0) pivot y, n12 = (0, 0, 1) pivot z.
//   Distinct pivots, so the per-wall calls do not conflict.
//
// oblique: x' = x + y, y' = .2 x + .6 y (z unchanged in 3D). In 2D, and in
// every z = const section in 3D:
//
//                       (1, .6)
//                      /
//                 10  /
//                    /    removed       ___ (1, .2)
//      domain       /          ___---'''
//                  /   ___---'''   11
//                 *---'
//                       domain
//
//   The removed wedge is about 20 degrees wide; the domain wraps around it.
//   n10 ~ (.6, -1) pivot y,  n11 ~ (-.2, 1) pivot y,  n12 = (0, 0, 1) pivot z.
//   Walls 10 and 11 pick the same pivot, so the per-wall calls drop one.
//
// nearly_parallel (2D only): x' = x + y, y' = 5e-13 y. The whole domain is
// flattened to a height of about 1e-12 and both walls run along +x:
//
//                    10: (0, 0) -> (1, 5e-13)
//            ____________________________
//   domain  *____________________________   removed sliver (angle 5e-13 rad,
//                                            exaggerated here)
//                    11: (0, 0) -> (1, 0)
//
//   n10 ~ (5e-13, -1) pivot y,  n11 = (0, 1) pivot y. The outward normals are
//   nearly opposite, so their average is close to zero. The two conditions
//   are still independent and must fix both components at the corner.
//
// changing_pivot (3D, two walls): the edge along z becomes the direction
// (1 - delta/2, -delta, 1), with delta = 1e-8. Section normal to the edge,
// with u = (1, 0, -1)/sqrt(2) and y in the plane of the page:
//
//                 y
//           10    ^    11
//             \   |   /
//              \  |  /     removed wedge, about 39 degrees
//               \ | /
//                \|/
//      domain     *      domain
//
//   n10 = (1, .5, -(1 - delta)) pivot x, since |x| beats |z| by delta.
//   n11 = (-1, .5, 1) pivot z, since x and z tie.
//   Substituting wall 10 into wall 11 leaves y + delta z = 0, which must use
//   pivot y. Keeping pivot z would give z = -y / delta.

enum class Geometry
{
  orthogonal,
  oblique,
  changing_pivot,
  nearly_parallel
};

enum class Method
{
  all_walls,
  per_wall,
  fix
};

const char *method_name(const Method method)
{
  switch (method)
  {
    case Method::all_walls:
      return "all walls";
    case Method::per_wall:
      return "per wall ";
    default:
      return "fix      ";
  }
}

std::string format(const double value, const double scale = 1.)
{
  std::ostringstream stream;
  stream << std::scientific << std::setprecision(1)
         << (std::abs(value) < 1e-10 * scale ? 0. : value);
  return stream.str();
}

// Affine maps to transform the mesh, written as q = A*p + t.
template <int dim>
Tensor<2, dim> linear_map(const Geometry geometry)
{
  const double   delta = 1e-8;
  Tensor<2, dim> A;
  for (unsigned int d = 0; d < dim; ++d)
    A[d][d] = 1.;
  if (geometry == Geometry::oblique)
  {
    A[0][0] = 1.;
    A[0][1] = 1.;
    A[1][0] = .2;
    A[1][1] = .6;
  }
  if (geometry == Geometry::nearly_parallel)
  {
    A[0][0] = 1.;
    A[0][1] = 1.;
    A[1][0] = 0.;
    A[1][1] = 5e-13;
  }
  if constexpr (dim == 3)
    if (geometry == Geometry::changing_pivot)
    {
      A[0][0] = .5;
      A[0][1] = -.5;
      A[0][2] = 1. - delta / 2.;
      A[1][0] = 1.;
      A[1][1] = 1.;
      A[1][2] = -delta;
    }
  return A;
}

template <int dim>
void apply_flux_constraints(const Method                        method,
                            const bool                          position,
                            const std::set<types::boundary_id> &walls,
                            const DoFHandler<dim>              &dofs,
                            const Mapping<dim>                 &mapping,
                            AffineConstraints<double>          &constraints)
{
  Functions::ZeroFunction<dim> zero(dim);
  if (method == Method::fix)
  {
    if (position)
    {
      std::map<types::boundary_id, BoundaryConditions::PseudosolidBC<dim>> bcs;
      for (const auto id : walls)
      {
        bcs[id].id   = id;
        bcs[id].type = BoundaryConditions::PseudosolidBCType::slip;
      }
      BoundaryConditions::apply_mesh_position_boundary_conditions<dim>(
        false, 0, dim, dofs, mapping, bcs, zero, zero, constraints);
    }
    else
    {
      std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>> bcs;
      for (const auto id : walls)
      {
        bcs[id].id   = id;
        bcs[id].type = BoundaryConditions::FluidBCType::slip;
      }
      BoundaryConditions::apply_velocity_boundary_conditions<dim>(
        false, 0, dim, dofs, mapping, bcs, zero, zero, constraints);
    }
    return;
  }

  FixedMeshPosition<dim> fixed_mesh(0, dim);

  /**
   * Add to @p constraints the flux constraints associated with the boundary/ies
   * stored in @p ids
   */
  const auto add = [&](const std::set<types::boundary_id> &ids) {
    if (position)
    {
      std::map<types::boundary_id, const Function<dim> *> functions;
      for (const auto id : ids)
        functions[id] = &fixed_mesh;
      VectorTools::compute_nonzero_normal_flux_constraints(
        dofs, 0, ids, functions, constraints, mapping, false);
    }
    else
      VectorTools::compute_no_normal_flux_constraints(
        dofs, 0, ids, constraints, mapping, false);
  };

  if (method == Method::all_walls)
    add(walls);
  else
    for (const auto id : walls)
      add({id});
}

// deal.II detects cycles in the constraints only in debug mode. In release
// mode, close() keeps substituting them forever. Check beforehand, so that
// both modes report the same thing.
bool has_cycle(const AffineConstraints<double> &constraints)
{
  // 1: on the current path, 2: no cycle reachable from this line.
  std::map<types::global_dof_index, unsigned int>    state;
  const std::function<bool(types::global_dof_index)> visit =
    [&](const types::global_dof_index index) {
      unsigned int &index_state = state[index];
      if (index_state != 0)
        return index_state == 1;
      index_state = 1;
      for (const auto &[other, weight] :
           *constraints.get_constraint_entries(index))
      {
        (void)weight;
        if (constraints.is_constrained(other) && visit(other))
          return true;
      }
      state[index] = 2;
      return false;
    };
  for (const auto &line : constraints.get_lines())
    if (visit(line.index))
      return true;
  return false;
}

/**
 * Tests the application of the flux constraints for each geometry and each
 * method, and writes a summary.
 */
template <int dim>
void compare_geometry(const Geometry     geometry,
                      const bool         position,
                      const unsigned int n_walls,
                      const std::string &case_name,
                      const bool         reverse_order)
{
  Triangulation<dim> tria;
  GridGenerator::hyper_L(tria, -1., 1., false);
  for (const auto &cell : tria.active_cell_iterators())
    for (const auto &face : cell->face_iterators())
      if (face->at_boundary())
        for (unsigned int d = 0; d < dim; ++d)
          if (std::abs(face->center()[d]) < 1e-12)
            face->set_boundary_id(
              10 + (reverse_order && d < n_walls ? n_walls - 1 - d : d));

  FESystem<dim>   fe(FE_Q<dim>(1), dim);
  DoFHandler<dim> dofs(tria);
  dofs.distribute_dofs(fe);
  MappingQ1<dim> mapping;
  const auto     reference_points =
    DoFTools::map_dofs_to_support_points(mapping, dofs);
  std::vector<unsigned int>            components(dofs.n_dofs());
  std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
  for (const auto &cell : dofs.active_cell_iterators())
  {
    cell->get_dof_indices(indices);
    for (unsigned int i = 0; i < indices.size(); ++i)
      components[indices[i]] = fe.system_to_component_index(i).first;
  }

  const std::array<double, 3> translation_values = {
    {.4, geometry == Geometry::nearly_parallel ? 0. : .2, .3}};
  const Tensor<2, dim> A = linear_map<dim>(geometry);
  Tensor<1, dim>       translation;
  for (unsigned int d = 0; d < dim; ++d)
    translation[d] = translation_values[d];
  GridTools::transform(
    [&](const Point<dim> &p) { return Point<dim>(A * p + translation); }, tria);

  // Exact unit normal of the reference plane p_k = 0 after the map: row k of
  // A^{-1}, normalized. The sign does not matter for the residuals.
  const Tensor<2, dim>        A_inverse = invert(A);
  std::vector<Tensor<1, dim>> normals(n_walls);
  for (unsigned int k = 0; k < n_walls; ++k)
  {
    for (unsigned int j = 0; j < dim; ++j)
      normals[k][j] = A_inverse[k][j];
    normals[k] /= normals[k].norm();
  }

  // Corner, and in 3D with two walls, the far end of the shared edge.
  std::vector<std::pair<std::string, Point<dim>>> nodes = {
    {"corner", Point<dim>()}};
  if constexpr (dim == 3)
    if (n_walls == 2)
      nodes.emplace_back("edge  ", Point<dim>(0., 0., 1.));

  std::set<types::boundary_id> walls;
  for (unsigned int d = 0; d < n_walls; ++d)
    walls.insert(10 + d);

  deallog << case_name << std::endl;
  for (const Method method : {Method::all_walls, Method::per_wall, Method::fix})
  {
    AffineConstraints<double> constraints;
    try
    {
      apply_flux_constraints<dim>(
        method, position, walls, dofs, mapping, constraints);
      if (has_cycle(constraints))
      {
        for (const auto &[node_name, node] : nodes)
          deallog << "  " << method_name(method) << " " << node_name
                  << " cycle in constraints" << std::endl;
        continue;
      }
      constraints.close();
    }
    catch (const ExceptionBase &e)
    {
      for (const auto &[node_name, node] : nodes)
        deallog << "  " << method_name(method) << " " << node_name << " throws "
                << e.get_exc_name() << std::endl;
      continue;
    }

    Vector<double> values(dofs.n_dofs());
    values = 7.;
    constraints.distribute(values);

    for (const auto &[node_name, node] : nodes)
    {
      Tensor<1, dim> u;
      unsigned int   n_found        = 0;
      unsigned int   n_free         = 0;
      double         largest_weight = 0.;
      for (unsigned int i = 0; i < values.size(); ++i)
        if ((reference_points.at(i) - node).norm_square() < 1e-24)
        {
          ++n_found;
          u[components[i]] = values[i];
          if (!constraints.is_constrained(i))
            ++n_free;
          else
            for (const auto &[index, weight] :
                 *constraints.get_constraint_entries(i))
            {
              (void)index;
              largest_weight = std::max(largest_weight, std::abs(weight));
            }
        }
      // Position slip keeps the node on its wall: g is the node position.
      const Tensor<1, dim> g =
        position ? Tensor<1, dim>(A * node + translation) : Tensor<1, dim>();
      double largest_residual = 0.;
      for (const auto &normal : normals)
        largest_residual =
          std::max(largest_residual, std::abs(normal * (u - g)));

      // Otherwise u = 0 would look like a correct fluid result.
      if (n_found != dim)
      {
        deallog << "  " << method_name(method) << " " << node_name << " found "
                << n_found << " of " << dim << " DoFs" << std::endl;
        continue;
      }
      deallog << "  " << method_name(method) << " " << node_name
              << " free=" << n_free << " (expected " << dim - n_walls
              << ") residual=" << format(largest_residual)
              << " weight=" << format(largest_weight) << std::endl;
    }
  }
}

template <int dim>
void compare_dimension()
{
  const std::array<std::pair<Geometry, const char *>, 4> geometries = {{
    {Geometry::orthogonal, "orthogonal"},
    {Geometry::oblique, "oblique"},
    {Geometry::changing_pivot, "changing pivot"},
    {Geometry::nearly_parallel, "nearly parallel"},
  }};
  for (const auto &[geometry, geometry_name] : geometries)
    for (const bool position : {false, true})
      for (unsigned int n_walls = 2; n_walls <= dim; ++n_walls)
        for (const bool reverse_order : {false, true})
        {
          if ((geometry == Geometry::changing_pivot &&
               (dim != 3 || n_walls != 2)) ||
              (geometry == Geometry::nearly_parallel && dim != 2))
            continue;
          const std::string case_name =
            std::to_string(dim) + "D " + geometry_name + " " +
            (position ? "position " : "fluid ") + std::to_string(n_walls) +
            " walls" + (reverse_order ? " reversed" : "");
          compare_geometry<dim>(
            geometry, position, n_walls, case_name, reverse_order);
        }
}

// Mesh position shifted by `shift` along y, used as the exact_slip data.
class ShiftedPosition : public Function<2>
{
public:
  explicit ShiftedPosition(const double shift)
    : Function<2>(2)
    , shift(shift)
  {}
  double value(const Point<2> &p, const unsigned int component) const override
  {
    return p[component] + (component == 1 ? shift : 0.);
  }

private:
  const double shift;
};

// Two boundary ids that impose the same wall equation at a shared node. The
// equation must be accepted when it is redundant and rejected when it
// contradicts the first one.
//
// Reference, before (x, y) -> length (x + shift_x, slope x + y + shift_y):
//
//   (-1, 1) +-------+-------+ (1, 1)
//           |       |       |
//           |       |       |
//   (-1, 0) +-------*-------+ (1, 0)
//              10       11
//            slip       exact_slip
//
// After the map, both faces lie on one straight line of slope `slope`, with
// normal n ~ (-slope, 1), and * lands at vertex = length (shift_x, shift_y).
// At *, both walls constrain the same normal direction and pick pivot y:
//
//   10: n.(x - p) = 0              p is the node position (FixedMeshPosition)
//   11: n.(x - p - (0, shift)) = 0 (ShiftedPosition)
//
// The equations coincide when shift = 0 and contradict each other otherwise.
// The 12 cases combine:
//  - length in {1e-6, 1e3, 1e6}: the tolerance must scale with the problem.
//  - translated: * lies on the line of slope `slope` through the origin, so
//    n.vertex is zero but is computed as the difference of two terms of size
//    ~.45 length. The roundoff left over must not be taken as a
//    contradiction. This case needs prescribed_value_scale.
//  - incompatible: shift = 1e-7 length, far above roundoff at every scale.
//
// Two methods are compared:
//  - per wall: one deal.II call for {10}, then one for {11}, exactly as
//    the code did before the fix. The second call finds y already
//    constrained and silently skips its line.
//  - fix: apply_mesh_position_boundary_conditions. Wall 11 reduces to an
//    equation without coefficients after substituting wall 10, so it is
//    skipped if its right-hand side is within roundoff. Otherwise the call
//    throws "Incompatible flux conditions".
//
// Each case logs either the exception, or the residuals of both equations at
// * divided by length, after distributing a constant vector.
// Expected: compatible cases give zero residuals for both methods. In
// incompatible cases, per wall leaves mms ~ -n_y 1e-7, i.e. wall 11 is
// ignored, while fix throws.
void compare_redundant_conditions()
{
  for (const double length : {1e-6, 1e3, 1e6})
    for (const bool translated : {false, true})
      for (const bool incompatible : {false, true})
      {
        const double     slope   = translated ? .2931265934486439 : .3;
        const double     shift_x = translated ? 1.5253538488765903 : 0.;
        const double     shift_y = translated ? slope * shift_x : .2;
        const double     shift   = incompatible ? length * 1e-7 : 0.;
        Triangulation<2> tria;
        GridGenerator::subdivided_hyper_rectangle(tria,
                                                  std::vector<unsigned int>{2,
                                                                            1},
                                                  Point<2>(-1., 0.),
                                                  Point<2>(1., 1.));
        for (const auto &cell : tria.active_cell_iterators())
          for (const auto &face : cell->face_iterators())
            if (face->at_boundary() && face->center()[1] == 0.)
              face->set_boundary_id(face->center()[0] < 0. ? 10 : 11);
        FESystem<2>   fe(FE_Q<2>(1), 2);
        DoFHandler<2> dofs(tria);
        dofs.distribute_dofs(fe);
        MappingQ1<2> mapping;
        const auto   reference_points =
          DoFTools::map_dofs_to_support_points(mapping, dofs);
        std::vector<unsigned int>            components(dofs.n_dofs());
        std::vector<types::global_dof_index> indices(fe.dofs_per_cell);
        for (const auto &cell : dofs.active_cell_iterators())
        {
          cell->get_dof_indices(indices);
          for (unsigned int i = 0; i < indices.size(); ++i)
            components[indices[i]] = fe.system_to_component_index(i).first;
        }
        GridTools::transform(
          [=](const Point<2> &p) {
            return Point<2>(length * (p[0] + shift_x),
                            length * (slope * p[0] + p[1] + shift_y));
          },
          tria);

        const Point<2> vertex(length * shift_x, length * shift_y);
        Tensor<1, 2>   normal;
        normal[0] = -slope;
        normal[1] = 1.;
        normal /= normal.norm();
        Tensor<1, 2> shifted_vertex = vertex;
        shifted_vertex[1] += shift;

        deallog << "redundant scale " << format(length)
                << (translated ? " translated" : "")
                << (incompatible ? " incompatible" : " compatible")
                << std::endl;
        for (const Method method : {Method::per_wall, Method::fix})
        {
          Functions::ZeroFunction<2> zero(2);
          ShiftedPosition            position(shift);
          AffineConstraints<double>  constraints;
          try
          {
            if (method == Method::fix)
            {
              std::map<types::boundary_id, BoundaryConditions::PseudosolidBC<2>>
                bcs;
              bcs[10].id   = 10;
              bcs[10].type = BoundaryConditions::PseudosolidBCType::slip;
              bcs[11].id   = 11;
              bcs[11].type = BoundaryConditions::PseudosolidBCType::exact_slip;
              BoundaryConditions::apply_mesh_position_boundary_conditions<2>(
                false, 0, 2, dofs, mapping, bcs, zero, position, constraints);
            }
            else
            {
              FixedMeshPosition<2> fixed_mesh(0, 2);
              VectorTools::compute_nonzero_normal_flux_constraints(
                dofs,
                0,
                {10},
                {{10, &fixed_mesh}},
                constraints,
                mapping,
                false);
              VectorTools::compute_nonzero_normal_flux_constraints(
                dofs, 0, {11}, {{11, &position}}, constraints, mapping, false);
            }
            if (has_cycle(constraints))
            {
              deallog << "  " << method_name(method)
                      << " vertex cycle in constraints" << std::endl;
              continue;
            }
            constraints.close();
          }
          catch (const ExceptionBase &e)
          {
            deallog << "  " << method_name(method) << " vertex throws "
                    << e.get_exc_name() << std::endl;
            continue;
          }

          Vector<double> values(dofs.n_dofs());
          values = length;
          constraints.distribute(values);
          Tensor<1, 2> u;
          unsigned int n_found = 0;
          for (unsigned int i = 0; i < values.size(); ++i)
            if (reference_points.at(i).norm_square() < 1e-24)
            {
              ++n_found;
              u[components[i]] = values[i];
            }
          if (n_found != 2)
          {
            deallog << "  " << method_name(method) << " vertex found "
                    << n_found << " of 2 DoFs" << std::endl;
            continue;
          }
          // Residuals of the slip and of the shifted exact_slip wall equations.
          deallog << "  " << method_name(method) << " vertex residual no_flux="
                  << format(normal * (u - vertex) / length)
                  << " mms=" << format(normal * (u - shifted_vertex) / length)
                  << std::endl;
        }
      }
}

// Homogeneous constraints, as for a Newton correction, must have zero
// inhomogeneities, also on walls whose prescribed flux data is nonzero.
//
// The reference L-shaped domain is translated by (.4, .2, .3), so walls 10
// (x = .4) and 11 (y = .2) do not pass through the origin, and the prescribed
// data is the constant vector (1, ..., 1):
//  - position: slip on wall 10 (x . n = X . n = .4) and exact_slip on wall 11
//    (x . n = 1).
//  - fluid: exact_solution with "dirichlet components" tangential on wall 10
//    and normal on wall 11 (u = (1, ..., 1)).
// Each case logs whether the constraints have a nonzero inhomogeneity: they do
// when nonhomogeneous, and must not when homogeneous.
template <int dim>
void check_homogeneous()
{
  Triangulation<dim> tria;
  GridGenerator::hyper_L(tria, -1., 1., false);
  for (const auto &cell : tria.active_cell_iterators())
    for (const auto &face : cell->face_iterators())
      if (face->at_boundary())
        for (unsigned int d = 0; d < 2; ++d)
          if (std::abs(face->center()[d]) < 1e-12)
            face->set_boundary_id(10 + d);
  Tensor<1, dim> translation;
  for (unsigned int d = 0; d < dim; ++d)
    translation[d] = std::array<double, 3>{{.4, .2, .3}}[d];
  GridTools::shift(translation, tria);

  FESystem<dim>   fe(FE_Q<dim>(1), dim);
  DoFHandler<dim> dofs(tria);
  dofs.distribute_dofs(fe);
  MappingQ1<dim> mapping;

  Functions::ConstantFunction<dim> data(1., dim);
  for (const bool position : {true, false})
    for (const bool homogeneous : {false, true})
    {
      AffineConstraints<double> constraints;
      if (position)
      {
        std::map<types::boundary_id, BoundaryConditions::PseudosolidBC<dim>>
          bcs;
        bcs[10].id   = 10;
        bcs[10].type = BoundaryConditions::PseudosolidBCType::slip;
        bcs[11].id   = 11;
        bcs[11].type = BoundaryConditions::PseudosolidBCType::exact_slip;
        BoundaryConditions::apply_mesh_position_boundary_conditions<dim>(
          homogeneous, 0, dim, dofs, mapping, bcs, data, data, constraints);
      }
      else
      {
        std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>> bcs;
        for (const types::boundary_id id : {10, 11})
        {
          bcs[id].id   = id;
          bcs[id].type = BoundaryConditions::FluidBCType::exact_solution;
          bcs[id].dirichlet_components =
            (id == 10) ? BoundaryConditions::DirichletComponents::tangential :
                         BoundaryConditions::DirichletComponents::normal;
        }
        BoundaryConditions::apply_velocity_boundary_conditions<dim>(
          homogeneous, 0, dim, dofs, mapping, bcs, data, data, constraints);
      }
      constraints.close();

      double largest_inhomogeneity = 0.;
      for (const auto &line : constraints.get_lines())
        largest_inhomogeneity =
          std::max(largest_inhomogeneity, std::abs(line.inhomogeneity));
      deallog << dim << "D " << (position ? "position" : "fluid   ")
              << (homogeneous ? " homogeneous   " : " nonhomogeneous")
              << " inhomogeneities "
              << (largest_inhomogeneity == 0. ? "zero" : "nonzero")
              << std::endl;
    }
}

// Linear vector field without zero component on the walls, used as the
// prescribed data g on the oblique walls below. Its components are
// 1 + y - x/2, 2 + x - y/2 in 2D, and 1 + y - x/2, 2 + z - y/2, 3 + x - z/2 in
// 3D.
template <int dim>
class LinearVelocity : public Function<dim>
{
public:
  LinearVelocity()
    : Function<dim>(dim)
  {}
  double value(const Point<dim> &p, const unsigned int component) const override
  {
    return 1. + component + p[(component + 1) % dim] - .5 * p[component];
  }
};

// Create the L-shaped domain with walls 10, 11 (and 12 in 3D) mapped by the
// oblique map and translated by (.4, .2, .3). Return the unit normal of
// wall 10 + k for each k.
template <int dim>
std::vector<Tensor<1, dim>>
make_oblique_l_shaped_domain(Triangulation<dim> &tria)
{
  GridGenerator::hyper_L(tria, -1., 1., false);
  for (const auto &cell : tria.active_cell_iterators())
    for (const auto &face : cell->face_iterators())
      if (face->at_boundary())
        for (unsigned int d = 0; d < dim; ++d)
          if (std::abs(face->center()[d]) < 1e-12)
            face->set_boundary_id(10 + d);
  const Tensor<2, dim> A = linear_map<dim>(Geometry::oblique);
  Tensor<1, dim>       translation;
  for (unsigned int d = 0; d < dim; ++d)
    translation[d] = std::array<double, 3>{{.4, .2, .3}}[d];
  GridTools::transform(
    [&](const Point<dim> &p) { return Point<dim>(A * p + translation); }, tria);

  // Row k of A^{-1}, normalized, as in compare_geometry()
  const Tensor<2, dim>        A_inverse = invert(A);
  std::vector<Tensor<1, dim>> normals(dim);
  for (unsigned int k = 0; k < dim; ++k)
  {
    for (unsigned int j = 0; j < dim; ++j)
      normals[k][j] = A_inverse[k][j];
    normals[k] /= normals[k].norm();
  }
  return normals;
}

// Prescribed tangential velocity (exact_solution with "dirichlet components =
// tangential") on the oblique walls of the L-shaped domain, with the linear
// data g above:
//
//  - per wall: for each of walls 10 and 11, alone.
//      deal.II: VectorTools::compute_nonzero_tangential_flux_constraints. The
//               tangential condition u x n = g x n is violated: deal.II writes
//               u_d = (n_d/n_k) u_k + g_d instead of
//               u_d = (n_d/n_k) u_k + g_d - (n_d/n_k) g_k.
//      fix:     apply_velocity_boundary_conditions, which must satisfy it.
//  - all walls: walls 10, 11 (and 12 in 3D) together with the fix, where the
//    conditions of the walls meet at the corner (and are redundant at the
//    corner and edges in 3D). Must satisfy u x n = g x n on each wall, and
//    give zero inhomogeneities when homogeneous.
//
// The residuals are taken at the vertices of the walls, after distributing a
// constant vector.
template <int dim>
void check_oblique_tangential()
{
  Triangulation<dim>                tria;
  const std::vector<Tensor<1, dim>> normals =
    make_oblique_l_shaped_domain(tria);

  FESystem<dim>   fe(FE_Q<dim>(1), dim);
  DoFHandler<dim> dofs(tria);
  dofs.distribute_dofs(fe);
  MappingQ1<dim>      mapping;
  LinearVelocity<dim> g;

  // Largest tangential part (I - n n)(u - g) at the vertices of the walls
  // @p walls, with n the normal of the wall of each face
  const auto largest_residual = [&](const AffineConstraints<double>    &c,
                                    const std::set<types::boundary_id> &walls) {
    Vector<double> values(dofs.n_dofs());
    values = 7.;
    c.distribute(values);
    double residual = 0.;
    for (const auto &cell : dofs.active_cell_iterators())
      for (const auto &face : cell->face_iterators())
        if (face->at_boundary() && walls.count(face->boundary_id()))
          for (unsigned int v = 0; v < face->n_vertices(); ++v)
          {
            Tensor<1, dim> u_minus_g;
            for (unsigned int d = 0; d < dim; ++d)
              u_minus_g[d] = values[face->vertex_dof_index(v, d)] -
                             g.value(face->vertex(v), d);
            const Tensor<1, dim> &normal = normals[face->boundary_id() - 10];
            u_minus_g -= (u_minus_g * normal) * normal;
            residual = std::max(residual, u_minus_g.norm());
          }
    return residual;
  };
  const auto apply_fix = [&](const std::set<types::boundary_id> &walls,
                             const bool                          homogeneous,
                             AffineConstraints<double>          &c) {
    std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>> bcs;
    for (const auto id : walls)
    {
      bcs[id].id   = id;
      bcs[id].type = BoundaryConditions::FluidBCType::exact_solution;
      bcs[id].dirichlet_components =
        BoundaryConditions::DirichletComponents::tangential;
    }
    BoundaryConditions::apply_velocity_boundary_conditions<dim>(
      homogeneous, 0, dim, dofs, mapping, bcs, g, g, c);
    c.close();
  };
  const auto satisfied = [](const double residual) {
    return residual < 1e-10 ? "satisfied" : "violated";
  };

  for (const types::boundary_id wall : {10, 11})
  {
    AffineConstraints<double> dealii_constraints;
    VectorTools::compute_nonzero_tangential_flux_constraints(
      dofs, 0, {wall}, {{wall, &g}}, dealii_constraints, mapping, false);
    dealii_constraints.close();
    deallog << dim << "D oblique wall " << wall << " deal.II u x n = g x n "
            << satisfied(largest_residual(dealii_constraints, {wall}))
            << std::endl;

    AffineConstraints<double> constraints;
    apply_fix({wall}, false, constraints);
    deallog << dim << "D oblique wall " << wall << " fix     u x n = g x n "
            << satisfied(largest_residual(constraints, {wall})) << std::endl;
  }

  std::set<types::boundary_id> walls;
  for (unsigned int d = 0; d < dim; ++d)
    walls.insert(10 + d);
  for (const bool homogeneous : {false, true})
  {
    AffineConstraints<double> constraints;
    try
    {
      apply_fix(walls, homogeneous, constraints);
    }
    catch (const ExceptionBase &e)
    {
      deallog << dim << "D oblique all walls throws " << e.get_exc_name()
              << std::endl;
      continue;
    }
    if (homogeneous)
    {
      bool zero = true;
      for (const auto &line : constraints.get_lines())
        zero = zero && line.inhomogeneity == 0.;
      deallog << dim << "D oblique all walls homogeneous inhomogeneities "
              << (zero ? "zero" : "nonzero") << std::endl;
    }
    else
      deallog << dim << "D oblique all walls fix u x n = g x n "
              << satisfied(largest_residual(constraints, walls)) << std::endl;
  }
}

// Partial Dirichlet conditions ("dirichlet components = normal" or
// "tangential") of the input_function and exact_solution types, for the
// velocity and the mesh position, on the oblique wall 10 of the L-shaped
// domain. The data is the linear g above, parsed from a parameter file for
// input_function.
//
// At each vertex of the wall, after distributing a constant vector:
//  - normal:     n . (u - g) = 0, with dim - 1 free components.
//  - tangential: (I - n n)(u - g) = 0, with 1 free component.
// When homogeneous, all inhomogeneities must vanish. A value other than "all"
// with another type (no_slip) must be rejected when reading the parameters.
// "none" adds no velocity constraint, and is rejected for the mesh position.
template <int dim>
void check_partial_dirichlet()
{
  Triangulation<dim>   tria;
  const Tensor<1, dim> normal = make_oblique_l_shaped_domain(tria)[0];

  FESystem<dim>   fe(FE_Q<dim>(1), dim);
  DoFHandler<dim> dofs(tria);
  dofs.distribute_dofs(fe);
  MappingQ1<dim>      mapping;
  LinearVelocity<dim> g;

  // The components of g, for the parameter file
  const std::array<std::string, 3> expressions = {
    {"1 + y - .5*x",
     dim == 2 ? "2 + x - .5*y" : "2 + z - .5*y",
     "3 + x - .5*z"}};

  for (const bool position : {false, true})
    for (const std::string type : {"input_function", "exact_solution"})
      for (const std::string components : {"normal", "tangential"})
      {
        std::ostringstream input;
        input << "set id = 10\n"
              << "set type = " << type << "\n"
              << "set dirichlet components = " << components << "\n";
        for (unsigned int d = 0; d < dim; ++d)
          input << "subsection " << (position ? "xyz" : "uvw")[d] << "\n"
                << "  set Function expression = " << expressions[d] << "\n"
                << "end\n";

        ParameterHandler                                               prm;
        std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>> fluid_bc;
        std::map<types::boundary_id, BoundaryConditions::PseudosolidBC<dim>>
          pseudosolid_bc;
        if (position)
          pseudosolid_bc[10].declare_parameters(prm);
        else
          fluid_bc[10].declare_parameters(prm);
        prm.parse_input_from_string(input.str());
        if (position)
          pseudosolid_bc[10].read_parameters(prm);
        else
          fluid_bc[10].read_parameters(prm);

        const auto apply = [&](const bool                 homogeneous,
                               AffineConstraints<double> &c) {
          if (position)
            BoundaryConditions::apply_mesh_position_boundary_conditions<dim>(
              homogeneous, 0, dim, dofs, mapping, pseudosolid_bc, g, g, c);
          else
            BoundaryConditions::apply_velocity_boundary_conditions<dim>(
              homogeneous, 0, dim, dofs, mapping, fluid_bc, g, g, c);
          c.close();
        };

        AffineConstraints<double> constraints;
        apply(false, constraints);
        Vector<double> values(dofs.n_dofs());
        values = 7.;
        constraints.distribute(values);

        double       residual = 0.;
        unsigned int min_free = dim, max_free = 0;
        for (const auto &cell : dofs.active_cell_iterators())
          for (const auto &face : cell->face_iterators())
            if (face->at_boundary() && face->boundary_id() == 10)
              for (unsigned int v = 0; v < face->n_vertices(); ++v)
              {
                Tensor<1, dim> u_minus_g;
                unsigned int   n_free = 0;
                for (unsigned int d = 0; d < dim; ++d)
                {
                  const auto dof = face->vertex_dof_index(v, d);
                  u_minus_g[d]   = values[dof] - g.value(face->vertex(v), d);
                  if (!constraints.is_constrained(dof))
                    ++n_free;
                }
                if (components == "normal")
                  residual = std::max(residual, std::abs(u_minus_g * normal));
                else
                  residual = std::max(
                    residual,
                    (u_minus_g - (u_minus_g * normal) * normal).norm());
                min_free = std::min(min_free, n_free);
                max_free = std::max(max_free, n_free);
              }

        AffineConstraints<double> homogeneous_constraints;
        apply(true, homogeneous_constraints);
        bool zero = true;
        for (const auto &line : homogeneous_constraints.get_lines())
          zero = zero && line.inhomogeneity == 0.;

        deallog << dim << "D " << (position ? "position " : "velocity ") << type
                << " " << components << ": "
                << (components == "normal" ? "n . (u - g) = 0 " :
                                             "(I - n n)(u - g) = 0 ")
                << (residual < 1e-10 ? "satisfied" : "violated")
                << ", free components " << min_free;
        if (max_free != min_free)
          deallog << " to " << max_free;
        deallog << ", homogeneous inhomogeneities "
                << (zero ? "zero" : "nonzero") << std::endl;
      }

  ParameterHandler                 prm;
  BoundaryConditions::FluidBC<dim> bc;
  bc.declare_parameters(prm);
  prm.parse_input_from_string(
    "set id = 10\nset type = no_slip\nset dirichlet components = normal\n");
  try
  {
    bc.read_parameters(prm);
    deallog << dim << "D velocity no_slip normal: accepted" << std::endl;
  }
  catch (const ExceptionBase &)
  {
    deallog << dim << "D velocity no_slip normal: rejected" << std::endl;
  }

  // Without strong components (none), the velocity is not constrained, and the
  // mesh position is rejected
  for (const std::string type : {"input_function", "exact_solution"})
  {
    ParameterHandler                                               prm_none;
    std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>> fluid_bc;
    fluid_bc[10].declare_parameters(prm_none);
    prm_none.parse_input_from_string("set id = 10\nset type = " + type +
                                     "\nset dirichlet components = none\n");
    fluid_bc[10].read_parameters(prm_none);

    AffineConstraints<double> constraints;
    BoundaryConditions::apply_velocity_boundary_conditions<dim>(
      false, 0, dim, dofs, mapping, fluid_bc, g, g, constraints);
    constraints.close();
    deallog << dim << "D velocity " << type
            << " none: " << constraints.n_constraints() << " constraints"
            << std::endl;
  }

  ParameterHandler                       prm_position;
  BoundaryConditions::PseudosolidBC<dim> position_bc;
  position_bc.declare_parameters(prm_position);
  prm_position.parse_input_from_string(
    "set id = 10\nset type = input_function\nset dirichlet components = "
    "none\n");
  try
  {
    position_bc.read_parameters(prm_position);
    deallog << dim << "D position input_function none: accepted" << std::endl;
  }
  catch (const ExceptionBase &)
  {
    deallog << dim << "D position input_function none: rejected" << std::endl;
  }
}

/**
 * Check compute_flux_imbalance() in the unit square or cube rotated by 30
 * degrees, with Q2 velocity:
 * - the quadratic data g = (x^2, y^2) in 2D, or (x^2, y^2, z^2) in 3D,
 *   prescribed by its normal component on all walls (exact_solution), is
 *   interpolated exactly, and its net flux balances the source f_p = div g;
 * - a uniform inward normal velocity prescribed on the last wall alone, with
 *   no_slip on the other walls (inflow without outflow) and no source, has a
 *   flux of a single sign, so that its imbalance and scale are equal in
 *   magnitude.
 */
template <int dim>
void check_prescribed_flux()
{
  using BoundaryConditions::DirichletComponents;
  using BoundaryConditions::FluidBCType;

  Triangulation<dim> tria;
  GridGenerator::hyper_cube(tria, 0., 1., /*colorize=*/true);
  const double   angle = numbers::PI / 6.;
  Tensor<2, dim> rotation;
  if constexpr (dim == 2)
  {
    GridTools::rotate(angle, tria);
    rotation = Physics::Transformations::Rotations::rotation_matrix_2d(angle);
  }
  else
  {
    const Tensor<1, 3> axis = Point<3>(1., 2., 3.) / std::sqrt(14.);
    GridTools::rotate(axis, angle, tria);
    rotation =
      Physics::Transformations::Rotations::rotation_matrix_3d(axis, angle);
  }
  tria.refine_global(dim == 2 ? 2 : 1);

  FESystem<dim>   fe(FE_Q<dim>(2), dim);
  DoFHandler<dim> dofs(tria);
  dofs.distribute_dofs(fe);
  const MappingQ1<dim> mapping;

  FunctionParser<dim> quadratic(dim);
  quadratic.initialize(FunctionParser<dim>::default_variable_names(),
                       dim == 2 ? "x*x; y*y" : "x*x; y*y; z*z",
                       {});
  // Velocity and pressure components, f_p = div g
  FunctionParser<dim> divergence(dim + 1);
  divergence.initialize(FunctionParser<dim>::default_variable_names(),
                        dim == 2 ? "0; 0; 2*x + 2*y" :
                                   "0; 0; 0; 2*x + 2*y + 2*z",
                        {});
  const Functions::ZeroFunction<dim> no_source(dim + 1);

  // Inward normal of the last wall, -R e_{dim-1}. The walls with lower ids
  // prescribe the shared nodes (the first constraint is kept), so the inflow
  // velocity vanishes on the other walls.
  std::vector<double> inward_normal(dim);
  for (unsigned int d = 0; d < dim; ++d)
    inward_normal[d] = -rotation[d][dim - 1];
  const Functions::ConstantFunction<dim> inflow(inward_normal);

  // Return the ratio |imbalance| / scale of the velocity prescribed by
  // exact_solution data @p g on the last wall, and by @p type on the other
  // walls, with @p components on all walls and source @p f
  const auto flux_ratio = [&](const FluidBCType         type,
                              const DirichletComponents components,
                              const Function<dim>      &g,
                              const Function<dim>      &f) {
    std::map<types::boundary_id, BoundaryConditions::FluidBC<dim>> fluid_bc;
    for (unsigned int id = 0; id < 2 * dim; ++id)
    {
      fluid_bc[id].id   = id;
      fluid_bc[id].type =
        (id == 2 * dim - 1) ? FluidBCType::exact_solution : type;
      fluid_bc[id].dirichlet_components = components;
    }

      AffineConstraints<double> constraints;
      BoundaryConditions::apply_velocity_boundary_conditions<dim>(
        false, 0, dim, dofs, mapping, fluid_bc, g, g, constraints);
      constraints.close();

      const auto [imbalance, scale] =
        BoundaryConditions::compute_flux_imbalance<dim>(
          dofs,
          hp::MappingCollection<dim>(mapping),
          hp::QCollection<dim>(QGauss<dim>(4)),
          hp::QCollection<dim - 1>(QGauss<dim - 1>(4)),
          0,
          dim,
          fluid_bc,
          constraints,
          f);
      return std::abs(imbalance) / scale;
    };

  deallog << dim
          << "D quadratic data with source div g, normal on all walls: "
             "imbalance "
          << (flux_ratio(FluidBCType::exact_solution,
                         DirichletComponents::normal,
                         quadratic,
                         divergence) < 1e-12 ?
                "zero" :
                "nonzero")
          << std::endl;
  deallog << dim << "D inflow without outflow: |imbalance| / scale = "
          << format(flux_ratio(FluidBCType::no_slip,
                               DirichletComponents::all,
                               inflow,
                               no_source))
          << std::endl;
}

int main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  deal_II_exceptions::disable_abort_on_exception();
  initlog();
  compare_dimension<2>();
  compare_dimension<3>();
  compare_redundant_conditions();
  check_homogeneous<2>();
  check_homogeneous<3>();
  check_oblique_tangential<2>();
  check_oblique_tangential<3>();
  check_partial_dirichlet<2>();
  check_partial_dirichlet<3>();
  check_prescribed_flux<2>();
  check_prescribed_flux<3>();
  return 0;
}
