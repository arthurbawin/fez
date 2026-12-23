
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/hp/mapping_collection.h>
#include <mesh_and_dof_tools.h>

template <int dim>
void get_owned_mesh_vertices(const Triangulation<dim> &triangulation,
                             const types::subdomain_id subdomain_id,
                             std::vector<bool>        &owned_vertices)
{
  owned_vertices.clear();
  owned_vertices.resize(triangulation.n_vertices(), false);

  // Start by marking all vertices touching an owned cell as owned
  for (const auto &cell : triangulation.active_cell_iterators())
    if (cell->is_locally_owned())
      for (const unsigned int v : cell->vertex_indices())
        owned_vertices[cell->vertex_index(v)] = true;

  // If a ghost cell with lesser id touches a vertex, mark it non-owned
  for (const auto &cell : triangulation.active_cell_iterators())
    if (cell->is_artificial() ||
        (cell->is_ghost() && cell->subdomain_id() < subdomain_id))
      for (const unsigned int v : cell->vertex_indices())
        owned_vertices[cell->vertex_index(v)] = false;
}

template void get_owned_mesh_vertices(const Triangulation<2> &,
                                      const types::subdomain_id,
                                      std::vector<bool> &);
template void get_owned_mesh_vertices(const Triangulation<3> &,
                                      const types::subdomain_id,
                                      std::vector<bool> &);

template <int dim>
std::set<Point<dim>, PointComparator<dim>>
get_mesh_vertices_on_boundary(const DoFHandler<dim>   &dof_handler,
                              const types::boundary_id boundary_id)
{
  const MPI_Comm comm = dof_handler.get_mpi_communicator();
  std::set<Point<dim>, PointComparator<dim>> vertices_on_boundary;
  std::vector<Point<dim>>                    local_vertices_on_boundary;

  // Mark based on faces
  for (const auto &cell : dof_handler.active_cell_iterators())
    for (const auto &face : cell->face_iterators())
      if (face->at_boundary() && face->boundary_id() == boundary_id)
        for (unsigned int i = 0; i < face->n_vertices(); ++i)
          local_vertices_on_boundary.push_back(face->vertex(i));

  std::vector<std::vector<Point<dim>>> gathered =
    Utilities::MPI::all_gather(comm, local_vertices_on_boundary);

  for (const auto &vec : gathered)
    for (const auto pt : vec)
      vertices_on_boundary.insert(pt);

  return vertices_on_boundary;
}

template std::set<Point<2>, PointComparator<2>>
get_mesh_vertices_on_boundary(const DoFHandler<2> &, const types::boundary_id);
template std::set<Point<3>, PointComparator<3>>
get_mesh_vertices_on_boundary(const DoFHandler<3> &, const types::boundary_id);

template <int dim, typename MappingType>
std::map<types::global_dof_index, Point<dim>>
map_dofs_to_support_points_by_component(const MappingType     &mapping,
                                        const DoFHandler<dim> &dof_handler,
                                        const ComponentMask   &mask)
{
  const unsigned int n_components =
    dof_handler.get_fe_collection().n_components();
  AssertThrow(mask.size() == 0 || mask.size() == n_components,
              ExcDimensionMismatch(mask.size(), n_components));

  std::map<types::global_dof_index, Point<dim>> support_points;
  for (unsigned int c = 0; c < n_components; ++c)
    if (mask.size() == 0 || mask[c])
    {
      ComponentMask component_mask(n_components, false);
      component_mask.set(c, true);
      support_points.merge(DoFTools::map_dofs_to_support_points(
        mapping, dof_handler, component_mask));
    }
  return support_points;
}

template std::map<types::global_dof_index, Point<2>>
map_dofs_to_support_points_by_component(const Mapping<2> &,
                                        const DoFHandler<2> &,
                                        const ComponentMask &);
template std::map<types::global_dof_index, Point<3>>
map_dofs_to_support_points_by_component(const Mapping<3> &,
                                        const DoFHandler<3> &,
                                        const ComponentMask &);
template std::map<types::global_dof_index, Point<2>>
map_dofs_to_support_points_by_component(const hp::MappingCollection<2> &,
                                        const DoFHandler<2> &,
                                        const ComponentMask &);
template std::map<types::global_dof_index, Point<3>>
map_dofs_to_support_points_by_component(const hp::MappingCollection<3> &,
                                        const DoFHandler<3> &,
                                        const ComponentMask &);
