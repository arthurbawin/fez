#ifndef MESH_AND_DOF_TOOLS_H
#define MESH_AND_DOF_TOOLS_H

#include <deal.II/base/point.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/component_mask.h>
#include <utilities.h>

#include <map>

using namespace dealii;

/**
 * Fill @p owned_vertices with a flag stating if the i-th local mesh vertex
 * is owned or not on the partition @p subdomain_id.
 *
 * This function exists because
 * GridTools::get_locally_owned_vertices(triangulation) provides mesh vertices
 * with multiple owners at the boundary of a partition, where we would want a
 * single owner. This function leaves out vertices touching ONLY ghost-cells,
 * which would be marked as owned with GridTools::get_locally_owned_vertices.
 */
template <int dim>
void get_owned_mesh_vertices(const Triangulation<dim> &triangulation,
                             const types::subdomain_id subdomain_id,
                             std::vector<bool>        &owned_vertices);

/**
 * Return the set of mesh vertices which belong to cell faces on the given
 * boundary "boundary_id". Mesh vertex indices are not unique across MPI ranks,
 * so this returns a set of Points instead of a more manageable global vertex
 * index.
 */
template <int dim>
std::set<Point<dim>, PointComparator<dim>>
get_mesh_vertices_on_boundary(const DoFHandler<dim>   &dof_handler,
                              const types::boundary_id boundary_id);

/**
 * Same as DoFTools::map_dofs_to_support_points(mapping, dof_handler, mask):
 * return the support points of the dofs of the components selected by
 * @p mask (all components if @p mask is empty).
 *
 * With a mask, DoFTools::map_dofs_to_support_points() takes the support points
 * from fe.get_sub_fe(mask), which only exists if the selected components form
 * a single base element of the FESystem. This is not the case for a vector
 * variable, e.g., the mesh position, discretized with dim copies of a scalar
 * element, as in FESystem(FE_Q<dim>(p) ^ dim, ...). This function calls
 * DoFTools::map_dofs_to_support_points() once per selected component instead,
 * each component being its own sub-element, and merges the results.
 */
template <int dim, typename MappingType>
std::map<types::global_dof_index, Point<dim>>
map_dofs_to_support_points_by_component(const MappingType     &mapping,
                                        const DoFHandler<dim> &dof_handler,
                                        const ComponentMask   &mask);

#endif
