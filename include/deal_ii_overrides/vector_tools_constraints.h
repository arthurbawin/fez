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

#ifndef DEAL_II_OVERRIDES_VECTOR_TOOLS_CONSTRAINTS_H
#define DEAL_II_OVERRIDES_VECTOR_TOOLS_CONSTRAINTS_H

#include <deal.II/base/function.h>
#include <deal.II/base/types.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/lac/affine_constraints.h>

#include <map>
#include <set>

using namespace dealii;

/**
 * Temporary replacements of deal.II functions with a bug, in the namespace
 * DealIIOverrides followed by the deal.II namespace of the function, under the
 * same name and with the same arguments. Each one is removed, and its callers
 * use deal.II's function again, once the bug is fixed in the deal.II versions
 * that fez supports.
 */
namespace DealIIOverrides
{
  namespace VectorTools
  {
    /**
     * Same as dealii::VectorTools::compute_nonzero_tangential_flux_constraints,
     * which imposes u x n = g x n, i.e. u - g parallel to n, with a corrected
     * right-hand side.
     *
     * Both start from the normal flux constraints, which pivot on the component
     * k of largest normal component:
     *
     *     u_k = - sum_{d != k} (n_d / n_k) u_d,
     *
     * and constrain the other components to
     *
     *     u_d = (n_d / n_k) u_k + g_d - (n_d / n_k) g_k,   d != k.
     *
     * deal.II (up to at least 9.8 and master of 2026-12-23) omits the term
     * -(n_d / n_k) g_k, so that its constraints are wrong where both n_d and
     * g_k are nonzero, e.g. on a wall which is not normal to a coordinate axis.
     *
     * As in deal.II, a node with several normals, at a sharp edge or corner of
     * the boundary, is constrained to u = g, and dofs already constrained in
     * @p constraints are skipped. The functions of @p function_map are
     * evaluated with vector_value() instead of value().
     */
    template <int dim>
    void compute_nonzero_tangential_flux_constraints(
      const DoFHandler<dim>                                     &dof_handler,
      const unsigned int                                         first_vector_component,
      const std::set<types::boundary_id>                        &boundary_ids,
      const std::map<types::boundary_id, const Function<dim> *> &function_map,
      AffineConstraints<double>                                 &constraints,
      const Mapping<dim>                                        &mapping,
      const bool use_manifold_for_normal = true);
  } // namespace VectorTools
} // namespace DealIIOverrides

#endif
