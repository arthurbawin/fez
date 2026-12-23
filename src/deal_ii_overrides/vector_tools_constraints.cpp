// ------------------------------------------------------------------------
//
// SPDX-License-Identifier: LGPL-2.1-or-later
// Copyright (C) 2015 - 2025 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Part of the source code is dual licensed under Apache-2.0 WITH
// LLVM-exception OR LGPL-2.1-or-later. Detailed license information
// governing the source code and code contributions can be found in
// LICENSE.md and CONTRIBUTING.md at the top level directory of deal.II.
//
// ------------------------------------------------------------------------

#include <deal.II/base/quadrature.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/hp/fe_values.h>
#include <deal.II/hp/mapping_collection.h>
#include <deal.II/hp/q_collection.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/vector_tools_constraints.h>
#include <deal_ii_overrides/vector_tools_constraints.h>

#include <array>
#include <vector>

namespace DealIIOverrides
{
  namespace VectorTools
  {
    template <int dim>
    void compute_nonzero_tangential_flux_constraints(
      const DoFHandler<dim>                                     &dof_handler,
      const unsigned int                                         first_vector_component,
      const std::set<types::boundary_id>                        &boundary_ids,
      const std::map<types::boundary_id, const Function<dim> *> &function_map,
      AffineConstraints<double>                                 &constraints,
      const Mapping<dim>                                        &mapping,
      const bool use_manifold_for_normal)
    {
      AffineConstraints<double> normal_constraints(
        constraints.get_locally_owned_indices(), constraints.get_local_lines());
      dealii::VectorTools::compute_no_normal_flux_constraints(
        dof_handler,
        first_vector_component,
        boundary_ids,
        normal_constraints,
        mapping,
        use_manifold_for_normal);

      // As in deal.II, evaluate the data at the face support points, which
      // assumes that all faces have the same number of dofs.
      const hp::FECollection<dim> &fe_collection =
        dof_handler.get_fe_collection();
      AssertDimension(dof_handler.get_fe().n_unique_faces(), 1);
      const unsigned int         face_no = 0;
      hp::MappingCollection<dim> mapping_collection;
      hp::QCollection<dim - 1>   face_quadrature_collection;
      for (unsigned int i = 0; i < fe_collection.size(); ++i)
      {
        mapping_collection.push_back(mapping);
        face_quadrature_collection.push_back(Quadrature<dim - 1>(
          fe_collection[i].get_unit_face_support_points(face_no)));
      }
      hp::FEFaceValues<dim> hp_fe_face_values(mapping_collection,
                                              fe_collection,
                                              face_quadrature_collection,
                                              update_quadrature_points);

      // The dofs of the vector components at each boundary node, and the
      // data g at this node
      std::map<std::array<types::global_dof_index, dim>, Vector<double>>
                                                            node_values;
      std::vector<types::global_dof_index>                  face_dofs;
      std::vector<std::array<types::global_dof_index, dim>> face_node_dofs;
      std::vector<Point<dim>>                               face_node_points;
      for (const auto &cell : dof_handler.active_cell_iterators())
        if (!cell->is_artificial())
          for (const unsigned int f : cell->face_indices())
            if (cell->face(f)->at_boundary() &&
                boundary_ids.count(cell->face(f)->boundary_id()) > 0)
            {
              const Function<dim> &function =
                *function_map.at(cell->face(f)->boundary_id());
              AssertDimension(function.n_components, dim);

              const FiniteElement<dim> &fe = cell->get_fe();
              face_dofs.resize(fe.n_dofs_per_face(f));
              cell->face(f)->get_dof_indices(face_dofs,
                                             cell->active_fe_index());
              hp_fe_face_values.reinit(cell, f);
              const FEFaceValues<dim> &fe_face_values =
                hp_fe_face_values.get_present_fe_values();

              face_node_dofs.clear();
              face_node_points.clear();
              for (unsigned int i = 0; i < face_dofs.size(); ++i)
              {
                const auto [component, node] =
                  fe.face_system_to_component_index(i, f);
                if (component < first_vector_component ||
                    component >= first_vector_component + dim)
                  continue;
                if (node >= face_node_dofs.size())
                {
                  face_node_dofs.resize(node + 1);
                  face_node_points.resize(node + 1);
                }
                face_node_dofs[node][component - first_vector_component] =
                  face_dofs[i];
                face_node_points[node] = fe_face_values.quadrature_point(i);
              }

              for (unsigned int node = 0; node < face_node_dofs.size(); ++node)
                if (node_values.find(face_node_dofs[node]) == node_values.end())
                {
                  Vector<double> g(dim);
                  function.vector_value(face_node_points[node], g);
                  node_values.emplace(face_node_dofs[node], g);
                }
            }

      for (const auto &[dofs, g] : node_values)
      {
        std::vector<unsigned int> pivots;
        for (unsigned int d = 0; d < dim; ++d)
          if (normal_constraints.is_constrained(dofs[d]))
            pivots.push_back(d);
        if (pivots.empty())
          continue;

        if (pivots.size() > 1)
        {
          for (unsigned int d = 0; d < dim; ++d)
            if (!constraints.is_constrained(dofs[d]))
              constraints.add_constraint(dofs[d], {}, g[d]);
          continue;
        }

        // The weights -n_d / n_k of the no normal flux constraint
        const unsigned int k = pivots[0];
        Tensor<1, dim>     weights;
        for (const auto &[index, weight] :
             *normal_constraints.get_constraint_entries(dofs[k]))
          for (unsigned int d = 0; d < dim; ++d)
            if (index == dofs[d])
              weights[d] = weight;

        for (unsigned int d = 0; d < dim; ++d)
          if (d != k && !constraints.is_constrained(dofs[d]))
          {
            if (weights[d] != 0.)
              constraints.add_constraint(dofs[d],
                                         {{dofs[k], -weights[d]}},
                                         g[d] + weights[d] * g[k]);
            else
              constraints.add_constraint(dofs[d], {}, g[d]);
          }
      }
    }

    // Explicit instantiations
    template void compute_nonzero_tangential_flux_constraints<2>(
      const DoFHandler<2> &,
      const unsigned int,
      const std::set<types::boundary_id> &,
      const std::map<types::boundary_id, const Function<2> *> &,
      AffineConstraints<double> &,
      const Mapping<2> &,
      const bool);
    template void compute_nonzero_tangential_flux_constraints<3>(
      const DoFHandler<3> &,
      const unsigned int,
      const std::set<types::boundary_id> &,
      const std::map<types::boundary_id, const Function<3> *> &,
      AffineConstraints<double> &,
      const Mapping<3> &,
      const bool);
  } // namespace VectorTools
} // namespace DealIIOverrides
