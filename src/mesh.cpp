
#include <boundary_conditions.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/patterns.h>
#include <deal.II/base/utilities.h>
#include <deal.II/distributed/fully_distributed_tria.h>
#include <deal.II/distributed/tria.h>
#include <deal.II/distributed/tria_base.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/manifold_lib.h>
#include <deal.II/grid/tria_description.h>
#include <deal.II/numerics/vector_tools.h>
#include <mesh.h>
#include <parameter_reader.h>
#include <parameters.h>

#include <map>
#include <memory>

namespace MeshTools
{
  /**
   * Read sequential mesh from Gmsh file.
   */
  template <int dim>
  void read_gmsh_mesh(Triangulation<dim> &serial_triangulation,
                      const std::string  &mesh_file)
  {
    GridIn<dim> grid_in;
    grid_in.attach_triangulation(serial_triangulation);

    std::ifstream input(mesh_file);
    AssertThrow(input, ExcMessage("Could not open mesh file: " + mesh_file));
    grid_in.read_msh(input);
  }

  template <int dim>
  void create_deal_ii_triangulation(Triangulation<dim>   &tria,
                                    ParameterReader<dim> &param,
                                    const bool            coarse_only = false);

  /**
   * Transfinite interpolation manifold for a triangulation created from a
   * refined copy of a coarse mesh, such as a p::f triangulation.
   *
   * deal.II's TransfiniteInterpolationManifold only works on the unrefined
   * triangulation it was initialized with, which must outlive it. This class
   * keeps the coarse mesh alive, shared by its clones, and forwards the new
   * points to its transfinite manifold, as for a p::d triangulation.
   *
   * It does not derive from TransfiniteInterpolationManifold, which deal.II
   * 9.9.0-pre's Triangulation::set_manifold() would replace by its own, whose
   * cells are all flat on a p::f triangulation.
   */
  template <int dim>
  class CoarseTransfiniteInterpolationManifold : public Manifold<dim>
  {
  public:
    CoarseTransfiniteInterpolationManifold(
      const std::shared_ptr<const Triangulation<dim>> &coarse_triangulation,
      const types::manifold_id                         manifold_id)
      : coarse_triangulation(coarse_triangulation)
      , manifold_id(manifold_id)
    {}

    std::unique_ptr<Manifold<dim>> clone() const override
    {
      return std::make_unique<CoarseTransfiniteInterpolationManifold>(
        coarse_triangulation, manifold_id);
    }

    Point<dim>
    get_new_point(const ArrayView<const Point<dim>> &surrounding_points,
                  const ArrayView<const double>     &weights) const override
    {
      return coarse_triangulation->get_manifold(manifold_id)
        .get_new_point(surrounding_points, weights);
    }

    void get_new_points(const ArrayView<const Point<dim>> &surrounding_points,
                        const Table<2, double>            &weights,
                        ArrayView<Point<dim>> new_points) const override
    {
      coarse_triangulation->get_manifold(manifold_id)
        .get_new_points(surrounding_points, weights, new_points);
    }

  private:
    const std::shared_ptr<const Triangulation<dim>> coarse_triangulation;
    const types::manifold_id                        manifold_id;
  };

  /**
   * Attach the manifolds of @p source, except the flat ones, to @p target.
   *
   * A transfinite manifold is replaced by a
   * CoarseTransfiniteInterpolationManifold, on the coarse mesh of the deal.II
   * preset set in @p param. @p source must be refined from this preset mesh.
   */
  template <int dim>
  void copy_manifolds(const Triangulation<dim> &source,
                      Triangulation<dim>       &target,
                      ParameterReader<dim>     &param)
  {
    std::shared_ptr<Triangulation<dim>> coarse_tria;

    for (const auto id : source.get_manifold_ids())
      if (id != numbers::flat_manifold_id)
      {
        if (dynamic_cast<const TransfiniteInterpolationManifold<dim> *>(
              &source.get_manifold(id)))
        {
          if (!coarse_tria)
          {
            coarse_tria = std::make_shared<Triangulation<dim>>();
            create_deal_ii_triangulation(*coarse_tria, param, true);
          }
          target.set_manifold(
            id, CoarseTransfiniteInterpolationManifold<dim>(coarse_tria, id));
        }
        else
          target.set_manifold(id, source.get_manifold(id));
      }
  }

  /**
   * Return true if the mesh is created with a deal.II preset.
   */
  template <int spacedim>
  bool uses_deal_ii_mesh(const ParameterReader<spacedim> &param)
  {
    return param.mesh.deal_ii_preset_mesh != "none" ||
           param.mesh.use_deal_ii_cube_mesh ||
           (param.mms_param.enable && param.mms_param.use_deal_ii_cube_mesh) ||
           (param.mms_param.enable &&
            param.mms_param.use_deal_ii_holed_plate_mesh);
  }

  /**
   * FIXME: the whole mesh is first read on all processes, then partitioned
   * and distributed. This won't work for really big meshes.
   */
  template <int dim, int spacedim>
  void partition_and_create_parallel_mesh(
    Triangulation<dim>                                    &serial_triangulation,
    parallel::DistributedTriangulationBase<dim, spacedim> &triangulation,
    ParameterReader<spacedim>                             &param)
  {
    MPI_Comm comm = triangulation.get_mpi_communicator();

    // Clear existing parallel triangulation
    triangulation.clear();

    // Partition serial triangulation
    GridTools::partition_triangulation(Utilities::MPI::n_mpi_processes(comm),
                                       serial_triangulation);

    // Create building blocks
    const TriangulationDescription::Description<dim> description =
      TriangulationDescription::Utilities::
        create_description_from_triangulation(serial_triangulation, comm);

    copy_manifolds(serial_triangulation, triangulation, param);

    // Create a fully distributed triangulation
    triangulation.create_triangulation(description);

    /**
     * Faces between ghost cells and the cells not stored on this process are at
     * the boundary of the local triangulation, where deal.II gives them the
     * default boundary id 0. Functions looping over the ghost cells, such as
     * VectorTools::interpolate_boundary_values(), would treat them as the
     * boundary 0 of the domain. Give them an id matching no boundary instead.
     */
    const types::boundary_id partition_boundary_id =
      numbers::internal_face_boundary_id - 1;
    for (const auto &cell : triangulation.active_cell_iterators())
      if (!cell->is_artificial())
        for (const auto f : cell->face_indices())
          if (cell->face(f)->at_boundary() &&
              !serial_triangulation.create_cell_iterator(cell->id())
                 ->face(f)
                 ->at_boundary())
            cell->face(f)->set_boundary_id(partition_boundary_id);
  }

  /**
   * Match the faces of each pair of periodic boundaries on the coarsest level
   * of @p tria, and register them with Triangulation::add_periodicity().
   *
   * A parallel::distributed::Triangulation requires this before any
   * refinement. A parallel::fullydistributed::Triangulation requires it on the
   * serial triangulation it is created from, so that the cells across the
   * periodic boundaries are in the ghost layer, and again on itself once
   * created or loaded.
   */
  template <int dim, int spacedim>
  void
  add_periodicity(Triangulation<dim, spacedim>                        &tria,
                  const std::vector<BoundaryConditions::PeriodicPair> &pairs)
  {
    if (pairs.empty())
      return;

    std::vector<GridTools::PeriodicFacePair<
      typename Triangulation<dim, spacedim>::cell_iterator>>
      periodic_faces;
    for (const auto &pair : pairs)
      GridTools::collect_periodic_faces(
        tria, pair.first_id, pair.second_id, pair.direction, periodic_faces);
    tria.add_periodicity(periodic_faces);
  }

  /**
   * Deal.II does not read the names of the physical entities (I think).
   * Read them here and assign them to their boundary id.
   */
  void read_gmsh_physical_names(const std::string                   &meshFile,
                                std::map<unsigned int, std::string> &tag2name,
                                std::map<std::string, unsigned int> &name2tag)
  {
    std::ifstream in(meshFile);
    AssertThrow(in, ExcMessage("Could not open file " + meshFile));

    std::string line;
    while (std::getline(in, line))
    {
      // Trim the possible trailing whitespaces
      line.erase(std::find_if(line.rbegin(),
                              line.rend(),
                              [](unsigned char ch) {
                                return !std::isspace(ch);
                              })
                   .base(),
                 line.end());

      if (line == "$PhysicalNames")
      {
        // Next line contains the number of entries
        unsigned int num;
        AssertThrow(in >> num,
                    ExcMessage("Invalid $PhysicalNames section in " +
                               meshFile));

        // Each of the next 'num' lines: <dim> <id> "<name>"
        for (unsigned int i = 0; i < num; ++i)
        {
          unsigned int dim, id;
          std::string  name;
          in >> dim >> id;
          in >> std::ws; // skip spaces before name
          std::getline(in, name);

          // Trim the possible trailing whitespaces
          name.erase(std::find_if(name.rbegin(),
                                  name.rend(),
                                  [](unsigned char ch) {
                                    return !std::isspace(ch);
                                  })
                       .base(),
                     name.end());

          // Gmsh usually puts the name in quotes; strip them
          if (!name.empty() && name.front() == '"')
          {
            name.erase(0, 1);
            if (!name.empty() && name.back() == '"')
              name.pop_back();
          }

          tag2name[id]   = name;
          name2tag[name] = id;
        }

        // Skip until end of section
        while (std::getline(in, line) && line != "$EndPhysicalNames")
          ;
        break;
      }
    }
  }

  /**
   * Convert @p tria to simplices, keeping its manifolds except the transfinite
   * ones. GridGenerator::convert_hypercube_to_simplex_mesh() keeps the manifold
   * ids but makes all manifolds flat, so they are saved and attached again.
   *
   * Transfinite manifolds are built on the quad/hex coarse cells of @p tria,
   * which the conversion replaces by simplices, so their cells stay flat: the
   * vertices they placed in prior refinements are kept, but later refinements
   * place new vertices on straight edges. On coarse meshes, a curved edge/face
   * next to such a flat cell can invert it with a high-order mapping (e.g. the
   * outer edge of the shell of the uniform channel with cylinder).
   */
  template <int dim>
  void convert_to_simplices_with_manifolds(Triangulation<dim> &tria,
                                           const unsigned int  n_divisions)
  {
    std::map<types::manifold_id, std::unique_ptr<Manifold<dim>>> manifolds;
    for (const auto id : tria.get_manifold_ids())
      if (id != numbers::flat_manifold_id &&
          !dynamic_cast<const TransfiniteInterpolationManifold<dim> *>(
            &tria.get_manifold(id)))
        manifolds[id] = tria.get_manifold(id).clone();

    GridGenerator::convert_hypercube_to_simplex_mesh(tria, tria, n_divisions);

    for (const auto &[id, manifold] : manifolds)
      tria.set_manifold(id, *manifold);
  }

  template <int dim>
  void create_cube(Triangulation<dim> &tria,
                   Parameters::Mesh   &mesh_param,
                   const double        min_corner,
                   const double        max_corner,
                   const unsigned int  refinements_per_direction)
  {
    GridGenerator::subdivided_hyper_cube(
      tria, refinements_per_direction, min_corner, max_corner, true);

    for (auto &cell : tria.active_cell_iterators())
      for (unsigned int f = 0; f < cell->n_faces(); ++f)
        if (cell->face(f)->at_boundary())
        {
          const auto   c   = cell->face(f)->center();
          const double tol = 1e-12;

          if (std::fabs(c[0] - min_corner) < tol)
            cell->face(f)->set_boundary_id(1); // x=0
          else if (std::fabs(c[0] - max_corner) < tol)
            cell->face(f)->set_boundary_id(2); // x=1
          else if (std::fabs(c[1] - min_corner) < tol)
            cell->face(f)->set_boundary_id(3); // y=0
          else if (std::fabs(c[1] - max_corner) < tol)
            cell->face(f)->set_boundary_id(4); // y=1

          if constexpr (dim == 3)
          {
            if (std::fabs(c[2] - min_corner) < tol)
              cell->face(f)->set_boundary_id(5); // z=0
            if (std::fabs(c[2] - max_corner) < tol)
              cell->face(f)->set_boundary_id(6); // z=1
          }
        }

    mesh_param.id2name.insert({1, "x_min"});
    mesh_param.id2name.insert({2, "x_max"});
    mesh_param.id2name.insert({3, "y_min"});
    mesh_param.id2name.insert({4, "y_max"});
    mesh_param.name2id.insert({"x_min", 1});
    mesh_param.name2id.insert({"x_max", 2});
    mesh_param.name2id.insert({"y_min", 3});
    mesh_param.name2id.insert({"y_max", 4});
    if constexpr (dim == 3)
    {
      mesh_param.id2name.insert({5, "z_min"});
      mesh_param.id2name.insert({6, "z_max"});
      mesh_param.name2id.insert({"z_min", 5});
      mesh_param.name2id.insert({"z_max", 6});
    }
  }

  template <int dim>
  void create_rectangle(Triangulation<dim> &tria,
                        Parameters::Mesh   &mesh_param,
                        const std::string  &parameters,
                        const unsigned int  refinement)
  {
    // Parse the "repetitions" part of the parameters and
    // multiply by the global refinement (for e.g. convergence studies)
    auto blocks      = Utilities::split_string_list(parameters, ':');
    auto repetitions = Utilities::split_string_list(blocks[0], ',');

    AssertThrow(
      blocks.size() > 1,
      ExcMessage(
        "The parsed arguments to create a rectangle/box mesh do not "
        "contain any \":\" separator. Please separate the arguments by "
        "a colon. The parsed parameters are : " +
        parameters));
    AssertThrow(
      repetitions.size() > 1,
      ExcMessage(
        "The parsed arguments to create a rectangle/box mesh should start by a "
        "comma-separated list of refinement per direction (e.g., nx, ny [, nz] "
        ": "
        "[remaining parameters]), but the given parameters are not separated "
        "by "
        "commas. The parsed parameters are : " +
        parameters));

    std::string updated_param = "";
    for (unsigned int d = 0; d < dim; ++d)
    {
      updated_param += std::to_string(std::stoi(repetitions[d]) * refinement);
      if (d < dim - 1)
        updated_param += ", ";
    }
    for (unsigned int i = 1; i < blocks.size(); ++i)
      updated_param += " : " + blocks[i];

    GridGenerator::generate_from_name_and_arguments(
      tria, "subdivided_hyper_rectangle", updated_param);

    // Use the boundary pattern obtained with "colorize = true" for
    // subdivided_hyper_rectangle.
    mesh_param.id2name.insert({0, "x_min"});
    mesh_param.id2name.insert({1, "x_max"});
    mesh_param.id2name.insert({2, "y_min"});
    mesh_param.id2name.insert({3, "y_max"});
    mesh_param.name2id.insert({"x_min", 0});
    mesh_param.name2id.insert({"x_max", 1});
    mesh_param.name2id.insert({"y_min", 2});
    mesh_param.name2id.insert({"y_max", 3});
    if constexpr (dim == 3)
    {
      mesh_param.id2name.insert({4, "z_min"});
      mesh_param.id2name.insert({5, "z_max"});
      mesh_param.name2id.insert({"z_min", 4});
      mesh_param.name2id.insert({"z_max", 5});
    }
  }

  template <int dim>
  void create_uniform_channel_with_cylinder(Triangulation<dim> &tria,
                                            Parameters::Mesh   &mesh_param,
                                            const std::string  &parameters)
  {
    auto blocks = Utilities::split_string_list(parameters, ':');

    AssertThrow(
      blocks.size() > 1,
      ExcMessage(
        "The parsed arguments to create a mesh of a uniform channel with "
        "cylinder do not "
        "contain any \":\" separator. Please separate the arguments by "
        "a colon. The parsed parameters are : " +
        parameters));

    GridGenerator::generate_from_name_and_arguments(
      tria, "uniform_channel_with_cylinder", parameters);

    // There is a typo in deal.II and the FlatManifold is not assigned in 2D
    // if use_transfinite_region (the 7th parameter) is false. Add it here
    // if needed.
    if (blocks[6] == "false")
      tria.set_manifold(1, FlatManifold<dim>());

    // Use the boundary pattern obtained with "colorize = true" for
    // uniform_channel_with_cylinder (see also grid_generator.h).
    mesh_param.id2name.insert({0, "inlet"});
    mesh_param.id2name.insert({1, "outlet"});
    mesh_param.id2name.insert({2, "cylinder"});
    mesh_param.id2name.insert({3, "bottom"});
    mesh_param.id2name.insert({4, "top"});
    mesh_param.name2id.insert({"inlet", 0});
    mesh_param.name2id.insert({"outlet", 1});
    mesh_param.name2id.insert({"cylinder", 2});
    mesh_param.name2id.insert({"bottom", 3});
    mesh_param.name2id.insert({"top", 4});
    if constexpr (dim == 3)
    {
      mesh_param.id2name.insert({5, "front"});
      mesh_param.id2name.insert({6, "back"});
      mesh_param.name2id.insert({"front", 5});
      mesh_param.name2id.insert({"back", 6});
    }
  }

  template <int dim>
  void create_backward_facing_step(Triangulation<dim> &tria,
                                   Parameters::Mesh   &mesh_param,
                                   const std::string  &parameters)
  {
    auto blocks = Utilities::split_string_list(parameters, ':');

    AssertThrow(
      blocks.size() > 1,
      ExcMessage(
        "The parsed arguments to create a mesh of a backward facing step do "
        "not contain any \":\" separator. Please separate the arguments by "
        "a colon. The parsed parameters are : " +
        parameters));

    GridGenerator::generate_from_name_and_arguments(tria,
                                                    "subdivided_hyper_L",
                                                    parameters);

    // GridGenerator::subdivided_hyper_L does not color the boundary faces,
    // so do it here (in 2D only for now).
    if constexpr (dim == 3)
      DEAL_II_NOT_IMPLEMENTED();

    mesh_param.id2name.insert({0, "inlet"});
    mesh_param.id2name.insert({1, "outlet"});
    mesh_param.id2name.insert({2, "walls"});
    mesh_param.name2id.insert({"inlet", 0});
    mesh_param.name2id.insert({"outlet", 1});
    mesh_param.name2id.insert({"walls", 2});

    const auto   bottom_left_str = Utilities::split_string_list(blocks[1], ',');
    const auto   top_right_str   = Utilities::split_string_list(blocks[2], ',');
    const double x_bottom_left   = std::stod(bottom_left_str[0]);
    const double x_top_right     = std::stod(top_right_str[0]);

    const double tol = 1e-10;
    for (const auto &cell : tria.active_cell_iterators())
      for (const unsigned int f : cell->face_indices())
        if (cell->face(f)->at_boundary())
        {
          // Discriminate based on the x-coordinate of the face's center
          const double dx = cell->face(f)->center()[0];

          if (std::abs(dx - x_bottom_left) < tol)
            cell->face(f)->set_boundary_id(mesh_param.name2id.at("inlet"));
          else if (std::abs(dx - x_top_right) < tol)
            cell->face(f)->set_boundary_id(mesh_param.name2id.at("outlet"));
          else
            cell->face(f)->set_all_boundary_ids(mesh_param.name2id.at("walls"));
        }
  }

  template <int dim>
  void create_holed_plate(Triangulation<dim> &tria,
                          Parameters::Mesh   &mesh_param)
  {
    GridGenerator::plate_with_a_hole(tria,
                                     0.15,
                                     0.25,
                                     0.25,
                                     0.25,
                                     0.25,
                                     0.25,
                                     Point<dim>(0.5, 0.5),
                                     0,
                                     1,
                                     1.,
                                     4,
                                     true);

    // Use the boundary pattern obtained with "colorize = true"
    mesh_param.id2name.insert({0, "x_min"});
    mesh_param.id2name.insert({1, "x_max"});
    mesh_param.id2name.insert({2, "y_min"});
    mesh_param.id2name.insert({3, "y_max"});
    mesh_param.id2name.insert({4, "hole"});
    mesh_param.name2id.insert({"x_min", 0});
    mesh_param.name2id.insert({"x_max", 1});
    mesh_param.name2id.insert({"y_min", 2});
    mesh_param.name2id.insert({"y_max", 3});
    mesh_param.name2id.insert({"hole", 4});
    if constexpr (dim == 3)
    {
      mesh_param.id2name.insert({5, "z_min"});
      mesh_param.id2name.insert({6, "z_max"});
      mesh_param.name2id.insert({"z_min", 5});
      mesh_param.name2id.insert({"z_max", 6});
    }
  }

  /**
   * Create a mesh for the large gas pocket impact (LGPI) multiphase benchmark,
   * which is a rectangular box minus a quarter of ellipse in the bottom left
   * corner. The coarse mesh is a Cartesian grid whose vertical line x = a
   * starts at the end (a, 0) of the ellipse, and whose lowest horizontal line
   * above the bottom is y = d > b. Left of x = a, the cells of the bottom row
   * start on the ellipse. The cell left of (a, 0) is nearly invalid, since
   * the ellipse is tangent to x = a there. Only implemented in 2D.
   *
   * The parameters are:
   *
   *  L, H : a, b : d : n_col, n_pad_x, n_pad_y :
   *                             use_uniform_angle_spacing : colorize,
   *
   * with L x H the dimensions of the box, a and b the semi-axes of the ellipse,
   * n_col, n_pad_x, n_pad_y the numbers of columns over the ellipse,
   * columns right of it and rows above d. n_pad_x = 0 or n_pad_y = 0 makes the
   * cells roughly square, of width a/n_col.
   *
   * The cells left of x = a and below y = d use a transfinite interpolation,
   * and the ellipse an EllipticalManifold, which places the new vertices on
   * the ellipse equally spaced in elliptic angle within each coarse edge. The
   * coarse vertices on the ellipse depend on use_uniform_angle_spacing:
   *
   * - false: the cartesian grids continues to the bottom, and the vertices lie
   *   below the column lines, as shown below. The last coarse edge, ending at
   * (a, 0), spans a larger elliptic angle than the others, so after refinement
   * the spacing along the ellipse jumps up at its start.
   *
   * @verbatim
   *
   *     |<----- n_col ----->|<--- n_pad_x --->|
   *
   *  H  +----+----+----+----+-----+-----+-----+
   *     |    |    |    |    |     |     |     | ^
   *     +----+----+----+----+-----+-----+-----+ | n_pad_y
   *     |    |    |    |    |     |     |     | v
   *  d  +----+----+----+----+-----+-----+-----+
   *     |    |    |    |    |     |     |     |
   *  b  *....*..  |    |    |     |     |     |
   *             ..*..  |    |     |     |     |
   *                  ..*.   |     |     |     |
   *                       . |     |     |     |
   *       ellipse          .|     |     |     |
   *  0                      *-----+-----+-----+
   *     0                   a                 L
   *
   * @endverbatim
   *
   * - true: the vertices are equally spaced in elliptic angle, so the spacing
   * along the ellipse varies smoothly at all levels, decreasing towards (a, 0)
   * if a > b. The column lines are slanted below d, from (x, d) to the ellipse,
   *   and the coarse cells there are more sheared. The bottom of the drawing
   *   becomes:
   *
   * @verbatim
   *
   *  d  +----+----+----+----+-----+-----+
   *     |     \    \    \   |     |     |
   *  b  *.......*.   \  \   |     |     |
   *               ....*  \  |     |     |
   *                    ..\  |     |     |
   *                       * |     |     |
   *       ellipse          .|     |     |
   *  0                      *-----+-----+
   *     0                   a
   *
   * @endverbatim
   */
  template <int dim>
  void create_lgpi_geometry(Triangulation<dim> &tria,
                            Parameters::Mesh   &mesh_param,
                            const std::string  &parameters);

  template <>
  void create_lgpi_geometry(Triangulation<2>  &tria,
                            Parameters::Mesh  &mesh_param,
                            const std::string &parameters)
  {
    // The pattern checks the number of blocks and values, and that the counts
    // are non-negative integers.
    using Arguments    = std::tuple<std::array<double, 2>,
                                 std::array<double, 2>,
                                 double,
                                 std::array<unsigned int, 3>,
                                 bool,
                                 bool>;
    const auto pattern = Patterns::Tools::Convert<Arguments>::to_pattern();
    AssertThrow(pattern->match(parameters),
                ExcMessage(
                  "Expected argument list as follows: L, H (box dimensions) : "
                  "a, b (ellipse semi-axes) : d (height of the lowest "
                  "horizontal grid line, > b) : n_col, n_pad_x, n_pad_y "
                  "(subdivisions over the ellipse, right of it and above d) : "
                  "use_uniform_angle_spacing : colorize. The parsed parameters "
                  "are : " +
                  parameters));
    const Arguments args =
      Patterns::Tools::Convert<Arguments>::to_value(parameters, *pattern);

    const double       length                    = std::get<0>(args)[0];
    const double       height                    = std::get<0>(args)[1];
    const double       a                         = std::get<1>(args)[0];
    const double       b                         = std::get<1>(args)[1];
    const double       d                         = std::get<2>(args);
    const unsigned int n_col                     = std::get<3>(args)[0];
    const unsigned int n_pad_x                   = std::get<3>(args)[1];
    const unsigned int n_pad_y                   = std::get<3>(args)[2];
    const bool         use_uniform_angle_spacing = std::get<4>(args);
    const bool         colorize                  = std::get<5>(args);

    // Lower left corner, 0 for now.
    const Point<2> corner;

    AssertThrow(a > 0. && b > 0., ExcMessage("Semi-axes must be positive."));
    AssertThrow(length > a,
                ExcMessage("The box must be longer than the ellipse: "
                           "need length > a."));
    AssertThrow(d > b && d < height,
                ExcMessage("The lowest horizontal grid line must lie between "
                           "the ellipse and the top: need b < d < height."));
    AssertThrow(n_col >= 1, ExcMessage("n_col must be at least 1."));

    const double tol = 1e-10 * std::max({a, b, length, height});

    // Subdivision counts right of x = a and above y = d; 0 makes the
    // cells roughly square, with the width a/n_col of the cells over the
    // ellipse.
    const auto n_subdivisions = [&](const double       width,
                                    const unsigned int requested) {
      if (requested > 0)
        return requested;
      return std::max(1u,
                      static_cast<unsigned int>(std::round(width * n_col / a)));
    };
    const unsigned int nx_right = n_subdivisions(length - a, n_pad_x);
    const unsigned int ny_top   = n_subdivisions(height - d, n_pad_y);

    // Cartesian grid: n_col columns over the ellipse, then nx_right columns
    // right of x = a; one row up to y = d, then ny_top rows above. With
    // colorize, the boundary ids are 0 (left), 1 (right), 2 (bottom) and
    // 3 (top).
    std::vector<std::vector<double>> step_sizes(2);
    step_sizes[0].assign(n_col, a / n_col);
    step_sizes[0].insert(step_sizes[0].end(),
                         nx_right,
                         (length - a) / nx_right);
    step_sizes[1].assign(1, d);
    step_sizes[1].insert(step_sizes[1].end(), ny_top, (height - d) / ny_top);
    GridGenerator::subdivided_hyper_rectangle(
      tria, step_sizes, corner, corner + Point<2>(length, height), colorize);

    // Bottom row. Left of x = a, the bottom faces are moved onto the ellipse
    // below, and the cells use a transfinite interpolation. Right of it, the
    // bottom faces are the bottom wall, with boundary id 4 (2 remains on the
    // ellipse). All other cells and lines are flat, so that the grid lines
    // x = a and y = d remain straight.
    const types::manifold_id ellipse_manifold_id = 0;
    const types::manifold_id tfi_manifold_id     = 1;
    for (const auto &cell : tria.active_cell_iterators())
      if (cell->face(2)->at_boundary()) // Face 2 is the bottom face
      {
        if (cell->center()[0] - corner[0] < a)
        {
          cell->set_manifold_id(tfi_manifold_id);
          cell->face(2)->set_manifold_id(ellipse_manifold_id);
        }
        else if (colorize)
          cell->face(2)->set_boundary_id(4);
      }

    // Move the bottom vertices left of x = a onto the ellipse: vertically,
    // below their column line, or equally spaced in elliptic angle, like the
    // vertices that the EllipticalManifold adds when refining.
    GridTools::transform(
      [&](const Point<2> &p) -> Point<2> {
        const double x = p[0] - corner[0];
        if (p[1] - corner[1] > tol || x > a - tol)
          return p;
        if (use_uniform_angle_spacing)
        {
          const double theta = numbers::PI / 2. * (1. - x / a);
          return corner + Point<2>(a * std::cos(theta), b * std::sin(theta));
        }
        return corner + Point<2>(x, b * std::sqrt(1. - x * x / (a * a)));
      },
      tria);

    if (std::abs(a - b) <= tol)
    {
      // a circle has eccentricity 0, which EllipticalManifold does not accept
      tria.set_manifold(ellipse_manifold_id, SphericalManifold<2>(corner));
    }
    else
    {
      Tensor<1, 2> major_axis;
      major_axis[(a > b) ? 0 : 1] = 1.;
      const double A              = std::max(a, b);
      const double B              = std::min(a, b);
      const double eccentricity   = std::sqrt(1. - (B * B) / (A * A));
      tria.set_manifold(ellipse_manifold_id,
                        EllipticalManifold<2, 2>(corner,
                                                 major_axis,
                                                 eccentricity));
    }

    TransfiniteInterpolationManifold<2> transfinite;
    transfinite.initialize(tria);
    tria.set_manifold(tfi_manifold_id, transfinite);

    if (colorize)
    {
      mesh_param.id2name.insert({0, "left"});
      mesh_param.id2name.insert({1, "right"});
      mesh_param.id2name.insert({2, "ellipse"});
      mesh_param.id2name.insert({3, "top"});
      mesh_param.id2name.insert({4, "bottom"});
      mesh_param.name2id.insert({"left", 0});
      mesh_param.name2id.insert({"right", 1});
      mesh_param.name2id.insert({"ellipse", 2});
      mesh_param.name2id.insert({"top", 3});
      mesh_param.name2id.insert({"bottom", 4});
    }
    else
    {
      // All boundary faces keep the default id 0: name it so that it can be
      // referred to in the boundary conditions.
      mesh_param.id2name.insert({0, "boundary"});
      mesh_param.name2id.insert({"boundary", 0});
    }
  }

  template <>
  void create_lgpi_geometry(Triangulation<3> &,
                            Parameters::Mesh &,
                            const std::string &)
  {
    DEAL_II_NOT_IMPLEMENTED();
  }

  /**
   * Create the deal.II preset mesh set in @p param. With @p coarse_only, the
   * presets built from a coarse mesh (all but the cube and the rectangle,
   * whose refinement is their number of subdivisions) are not refined, and the
   * mesh is not converted to simplices.
   */
  template <int dim>
  void create_deal_ii_triangulation(Triangulation<dim>   &tria,
                                    ParameterReader<dim> &param,
                                    const bool            coarse_only)
  {
    const bool convert_to_simplices =
      !coarse_only && !param.finite_elements.use_quads;

    // Number of global refinements of the presets built from a coarse mesh (0
    // for the cube and the rectangle, refined by their number of subdivisions)
    unsigned int n_global_refinements =
      coarse_only ? 0 :
                    (param.mms_param.enable ? param.mms_param.mesh_suffix :
                                              param.mesh.refinement_level);

    const std::vector<BoundaryConditions::PeriodicPair> periodic_pairs =
      param.get_periodic_boundary_pairs();
    AssertThrow(periodic_pairs.empty() ||
                  (param.mesh.deal_ii_preset_mesh != "backward facing step" &&
                   param.mesh.deal_ii_preset_mesh != "lgpi"),
                ExcMessage("The deal.II preset mesh \"" +
                           param.mesh.deal_ii_preset_mesh +
                           "\" has no periodic boundaries."));

    // The cube and rectangle have only flat manifolds, and can be rotated
    bool is_cube_or_rectangle = false;

    if (param.mesh.deal_ii_preset_mesh == "cube" ||
        param.mesh.use_deal_ii_cube_mesh ||
        param.mms_param.use_deal_ii_cube_mesh)
    {
      is_cube_or_rectangle          = true;
      const double       min_corner = (dim == 2) ? 0. : 0.;
      const double       max_corner = 1.;
      const unsigned int refinement_level =
        param.with_tree_based_adaptation() ?
          param.mesh.refinement_level :
          (param.mms_param.enable ?
             static_cast<unsigned int>(
               std::pow(2, param.mms_param.mesh_suffix + 1)) :
             param.mesh.refinement_level);
      create_cube(tria, param.mesh, min_corner, max_corner, refinement_level);
      n_global_refinements = 0;
    }
    else if (param.mesh.deal_ii_preset_mesh == "rectangle")
    {
      is_cube_or_rectangle = true;
      const unsigned int refinement_level =
        param.with_tree_based_adaptation() ?
          param.mesh.refinement_level :
          (param.mms_param.enable ?
             static_cast<unsigned int>(
               std::pow(2, param.mms_param.mesh_suffix)) :
             param.mesh.refinement_level);
      create_rectangle(tria,
                       param.mesh,
                       param.mesh.deal_ii_mesh_param,
                       refinement_level);
      n_global_refinements = 0;
    }
    else if (param.mesh.deal_ii_preset_mesh == "holed plate" ||
             param.mms_param.use_deal_ii_holed_plate_mesh)
    {
      create_holed_plate(tria, param.mesh);
    }
    else if (param.mesh.deal_ii_preset_mesh == "uniform channel with cylinder")
    {
      create_uniform_channel_with_cylinder(tria,
                                           param.mesh,
                                           param.mesh.deal_ii_mesh_param);
    }
    else if (param.mesh.deal_ii_preset_mesh == "backward facing step")
    {
      create_backward_facing_step(tria,
                                  param.mesh,
                                  param.mesh.deal_ii_mesh_param);
    }
    else if (param.mesh.deal_ii_preset_mesh == "lgpi")
    {
      create_lgpi_geometry(tria, param.mesh, param.mesh.deal_ii_mesh_param);
    }
    else
    {
      AssertThrow(false,
                  ExcMessage("Mesh creation for deal.II preset geometry \"" +
                             param.mesh.deal_ii_preset_mesh +
                             "\" is not implemented."));
    }

    // Rotation, before matching the periodic faces and refining
    const double rotation_angle = param.mesh.rotation_angle;
    if (rotation_angle != 0.)
    {
      AssertThrow(is_cube_or_rectangle,
                  ExcMessage("Only the cube and rectangle presets can be "
                             "rotated: the manifolds of the other presets "
                             "would not be rotated with the mesh."));
      AssertThrow(periodic_pairs.empty(),
                  ExcMessage("A rotated preset cannot have periodic "
                             "boundaries, whose translation must be along a "
                             "coordinate direction."));
      const double angle = rotation_angle * numbers::PI / 180.;
      if constexpr (dim == 2)
        GridTools::rotate(angle, tria);
      else
        GridTools::rotate(param.mesh.rotation_axis, angle, tria);
    }

    // Matched on the coarse mesh, before its refinement
    if (!convert_to_simplices)
      add_periodicity(tria, periodic_pairs);

    tria.refine_global(n_global_refinements);

    if (convert_to_simplices)
    {
      convert_to_simplices_with_manifolds(tria, (dim == 2) ? 2u : 6u);
      // Conversion creates a new coarse mesh: rematch periodic faces
      add_periodicity(tria, periodic_pairs);
    }
  }


  /**
   * Perform checks on the mesh boundary ids and entities.
   */
  template <int dim>
  void check_boundary_ids(Triangulation<dim>         &serial_triangulation,
                          const ParameterReader<dim> &param)
  {
    std::map<types::boundary_id, unsigned int> boundary_count;
    for (const auto &face : serial_triangulation.active_face_iterators())
      if (face->at_boundary())
        boundary_count[face->boundary_id()]++;

    /**
     * TODO: In some meshes, there remains boundary geometric entities which are
     * not part of any physical entity, which are read by deal.II with boundary
     * id 0. Filtering them out of the mesh can be very tedious, here they are
     * simply set as unused, but associated boundary conditions are still
     * required in the parameter file. This should be treated here.
     */
    // for (const auto &[id, count] : boundary_count)
    //   if(id == 0 && param.mesh.id2name.count(id) == 0)
    //   {
    //     param.mesh.id2name[id] = "BOUNDARY_IS_UNUSED";
    //     param.mesh.name2id["BOUNDARY_IS_UNUSED"] = id;
    //   }

    /**
     * Check that all boundary ids found in the mesh have a matching name in the
     * mesh file. That is, all boundaries must be part of a named Gmsh
     * Physical Entity.
     */
    for (const auto &[id, count] : boundary_count)
      AssertThrow(
        param.mesh.id2name.count(id) == 1,
        ExcMessage(
          "In mesh file " + param.mesh.filename +
          " :\n"
          "Deal.ii read a boundary entity with id " +
          std::to_string(id) +
          " in the mesh, but no named Physical Entity with this tag "
          "was read from the mesh file. This typically happens if there is a "
          "geometric entity (i.e., a boundary curve or surface) in the mesh "
          "that "
          "is not associated to any named Physical Entity. Make sure that all "
          "boundaries are part of a named group."));

    /**
     * Check that all boundary ids found in the mesh have a matching name in the
     * parameter file.
     * For now, all dim-1 dimensional boundary entity should have an assigned
     * boundary condition in the parameter file.
     */
    for (const auto &[id, count] : boundary_count)
    {
      if (param.fluid_bc.size() > 0)
      {
        // Check that each boundary id appears in the fluid boundary conditions
        AssertThrow(param.fluid_bc.find(id) != param.fluid_bc.end(),
                    ExcMessage(
                      "In mesh file " + param.mesh.filename +
                      " :\n"
                      "No fluid boundary condition was assigned to boundary " +
                      std::to_string(id) + " (" + param.mesh.id2name.at(id) +
                      "). For now, all boundaries must be assigned a boundary "
                      "condition for all relevant fields."));
      }

      if (param.pseudosolid_bc.size() > 0)
      {
        // Check that each boundary id appears in the pseudosolid boundary
        // conditions
        AssertThrow(
          param.pseudosolid_bc.find(id) != param.pseudosolid_bc.end(),
          ExcMessage(
            "In mesh file " + param.mesh.filename +
            " :\n"
            "No pseudosolid boundary condition was assigned to boundary " +
            std::to_string(id) + " (" + param.mesh.id2name.at(id) +
            "). For now, all boundaries must be assigned a boundary "
            "condition for all relevant fields."));
      }

      if (param.cahn_hilliard_bc.size() > 0)
      {
        // Check that each boundary id appears in the CH boundary conditions
        AssertThrow(
          param.cahn_hilliard_bc.find(id) != param.cahn_hilliard_bc.end(),
          ExcMessage(
            "In mesh file " + param.mesh.filename +
            " :\n"
            "No Cahn-Hilliard boundary condition was assigned to boundary " +
            std::to_string(id) + " (" + param.mesh.id2name.at(id) +
            "). For now, all boundaries must be assigned a boundary "
            "condition for all relevant fields."));
      }

      if (param.heat_bc.size() > 0)
      {
        // Check that each boundary id appears in the heat boundary conditions
        AssertThrow(param.heat_bc.find(id) != param.heat_bc.end(),
                    ExcMessage(
                      "In mesh file " + param.mesh.filename +
                      " :\n"
                      "No heat boundary condition was assigned to boundary " +
                      std::to_string(id) + " (" + param.mesh.id2name.at(id) +
                      "). For now, all boundaries must be assigned a boundary "
                      "condition for all relevant fields."));
      }
    }
  }

  template <int dim, typename BCType>
  void check_single_boundary_condition(const BCType               &bc,
                                       const ParameterReader<dim> &param)
  {
    // Check that boundary id given in parameter file exists in the mesh
    AssertThrow(param.mesh.id2name.count(bc.id) == 1,
                ExcMessage(
                  "In mesh file " + param.mesh.filename +
                  " :\n"
                  "A " +
                  bc.physics_str +
                  " boundary condition is prescribed on a mesh "
                  "domain (Physical Entity) with id " +
                  std::to_string(bc.id) +
                  ", but this id either does not exist in the mesh or appears "
                  "more than one time, which is not supported."));

    // Check that the boundary name exists
    AssertThrow(
      param.mesh.name2id.count(bc.gmsh_name) == 1,
      ExcMessage("In mesh file " + param.mesh.filename +
                 " :\n"
                 "A " +
                 bc.physics_str +
                 " boundary condition is prescribed on a mesh domain (Physical "
                 "Entity) named \"" +
                 bc.gmsh_name +
                 "\", but this entity either does not exist in the mesh or "
                 "appears more than one time, which is not supported."
                 " This entity appears exactly " +
                 std::to_string(param.mesh.name2id.count(bc.gmsh_name)) +
                 " times in the mesh."));

    // Check that the prescribed name and id match in the mesh
    AssertThrow(param.mesh.id2name.at(bc.id) == bc.gmsh_name,
                ExcMessage(
                  "In mesh file " + param.mesh.filename +
                  " :\n"
                  "A " +
                  bc.physics_str +
                  " boundary condition is prescribed on entity \"" +
                  bc.gmsh_name + "\" with id " + std::to_string(bc.id) +
                  ", but this id does not match this entity in the "
                  "mesh. Instead, the entity exists in the mesh with id " +
                  std::to_string(param.mesh.name2id.at(bc.gmsh_name)) +
                  " and id " + std::to_string(bc.id) + " exists with name \"" +
                  param.mesh.id2name.at(bc.id) + "\"."));
  }

  /**
   * Checks that the boundary conditions are compatible with the mesh:
   *
   * - all prescribed ids exist in the mesh
   * - all prescribed names exist and are attached to matching ids
   */
  template <int dim>
  void
  check_boundary_conditions_compatibility(const ParameterReader<dim> &param)
  {
    // Check fluid conditions
    for (const auto &[id, bc] : param.fluid_bc)
      check_single_boundary_condition(bc, param);
    // Check pseudosolid conditions
    for (const auto &[id, bc] : param.pseudosolid_bc)
      check_single_boundary_condition(bc, param);
    // Check temperature conditions
    for (const auto &[id, bc] : param.heat_bc)
      check_single_boundary_condition(bc, param);
    // Check Cahn-Hilliard conditions
    for (const auto &[id, bc] : param.cahn_hilliard_bc)
      check_single_boundary_condition(bc, param);
  }

  template <int dim, int spacedim>
  void print_mesh_info(
    const Triangulation<dim> &serial_triangulation,
    const parallel::DistributedTriangulationBase<dim, spacedim> &triangulation,
    const ParameterReader<dim>                                  &param)
  {
    MPI_Comm           comm = triangulation.get_mpi_communicator();
    const unsigned int rank = Utilities::MPI::this_mpi_process(comm);

    if (rank == 0 && param.mesh.verbosity == Parameters::Verbosity::verbose)
    {
      std::map<types::boundary_id, unsigned int> boundary_count;
      for (const auto &face : serial_triangulation.active_face_iterators())
        if (face->at_boundary())
          boundary_count[face->boundary_id()]++;

      std::cout << "Mesh info:" << std::endl
                << " dimension: " << dim << std::endl
                << " no. of cells: "
                << serial_triangulation.n_global_active_cells() << std::endl;

      std::cout << " boundary indicators: ";
      for (const auto &[id, count] : boundary_count)
        std::cout << id << '(' << count << " faces) ";
      std::cout << std::endl;

      for (const auto &[id, name] : param.mesh.id2name)
        std::cout << "ID " << id << " -> " << name << "\n";
    }
  }

  template <int dim, int spacedim>
  void write_partition_gmsh(
    parallel::DistributedTriangulationBase<dim, spacedim> &triangulation,
    const ParameterReader<spacedim>                       &param)
  {
    MPI_Comm           comm = triangulation.get_mpi_communicator();
    const unsigned int rank = Utilities::MPI::this_mpi_process(comm);

    std::ofstream outfile(param.output.output_dir + "partitions_proc" +
                          std::to_string(rank) + ".pos");
    outfile << "View \"partitions_proc" + std::to_string(rank) + "\"{"
            << std::endl;

    for (const auto &cell : triangulation.active_cell_iterators())
    {
      const std::string id = std::to_string(cell->subdomain_id());
      outfile << ((dim == 2) ? "ST(" : "SS(");
      for (unsigned int v = 0; v < cell->n_vertices(); ++v)
      {
        const Point<spacedim> &p = cell->vertex(v);
        if constexpr (spacedim == 2)
          outfile << p[0] << "," << p[1] << ",0."
                  << ((v == cell->n_vertices() - 1) ? "" : ",");
        else
          outfile << p[0] << "," << p[1] << "," << p[2]
                  << ((v == cell->n_vertices() - 1) ? "" : ",");
      }
      if constexpr (dim == 2)
        outfile << "){" << id << "," << id << "," << id << "};" << std::endl;
      else
        outfile << "){" << id << "," << id << "," << id << "," << id << "};"
                << std::endl;
    }

    outfile << "};" << std::endl;
    outfile.close();
  }

  template <int dim, int spacedim>
  void read_mesh(
    parallel::DistributedTriangulationBase<dim, spacedim> &triangulation,
    ParameterReader<spacedim>                             &param)
  {
    Triangulation<dim>  serial_triangulation;
    Triangulation<dim> *tria = &serial_triangulation;

    /**
     * If using a p4est triangulation, do not use a temporary triangulation,
     * simply create the mesh with the input triangulation.
     */
    if (dynamic_cast<const parallel::distributed::Triangulation<dim, spacedim>
                       *>(&triangulation))
    {
      tria = &triangulation;
    }

    if (uses_deal_ii_mesh(param))
    {
      create_deal_ii_triangulation(*tria, param);

      // Write to Gmsh's .msh format
      if (param.debug.write_dealii_mesh_as_msh)
      {
        if (Utilities::MPI::this_mpi_process(
              triangulation.get_mpi_communicator()) == 0)
        {
          GridOut grid_out;
          if (dynamic_cast<const parallel::fullydistributed::
                             Triangulation<dim, spacedim> *>(&triangulation))
          {
            // Using a p::f::Triangulation: the actual triangulation has not yet
            // been created, so simply write the current serial triangulation as
            // .msh from the root process.
            grid_out.write_msh(*tria,
                               param.output.output_dir +
                                 "mesh_from_dealii.msh");
          }
          else if (dynamic_cast<
                     const parallel::distributed::Triangulation<dim, spacedim>
                       *>(&triangulation))
          {
            // Using a p::d::Triangulation: write_msh does not seem to work in
            // parallel, and neither does creating a serial triangulation from a
            // description obtained from a p::d::Triangulation. Instead, we
            // create a new serial triangulation and write it as .msh.
            Triangulation<dim> serial_tria;
            create_deal_ii_triangulation(serial_tria, param);
            grid_out.write_msh(serial_tria,
                               param.output.output_dir +
                                 "mesh_from_dealii.msh");
          }
          else
            DEAL_II_ASSERT_UNREACHABLE();
        }
      }
    }
    else
    {
      // Read Gmsh .msh4 mesh file
      read_gmsh_mesh(*tria, param.mesh.filename);

      // Manually read the Gmsh entity names and store them
      read_gmsh_physical_names(param.mesh.filename,
                               param.mesh.id2name,
                               param.mesh.name2id);

      // Add periodicity
      add_periodicity(*tria, param.get_periodic_boundary_pairs());
    }

    if (dynamic_cast<
          const parallel::fullydistributed::Triangulation<dim, spacedim> *>(
          &triangulation))
    {
      partition_and_create_parallel_mesh(*tria, triangulation, param);

      // Set periodic faces on the p::f::t as well
      add_periodicity(triangulation, param.get_periodic_boundary_pairs());
    }

    if (param.debug.write_partition_pos_gmsh)
      write_partition_gmsh(triangulation, param);
    print_mesh_info(*tria, triangulation, param);
    check_boundary_ids(*tria, param);
    check_boundary_conditions_compatibility(param);
  }

  template <int dim, int spacedim>
  void load_mesh(
    parallel::DistributedTriangulationBase<dim, spacedim> &triangulation,
    const std::string                                     &filename,
    ParameterReader<spacedim>                             &param)
  {
    if (uses_deal_ii_mesh(param))
    {
      // Same mesh as in read_mesh(), only for its manifolds
      Triangulation<dim> serial_triangulation;
      create_deal_ii_triangulation(serial_triangulation, param);
      copy_manifolds(serial_triangulation, triangulation, param);
    }

    triangulation.load(filename);

    // As in read_mesh(), so that the next checkpoint also keeps the cells
    // across the periodic boundaries in the ghost layers
    add_periodicity(triangulation, param.get_periodic_boundary_pairs());
  }

  template void
  read_mesh(parallel::DistributedTriangulationBase<2> &triangulation,
            ParameterReader<2>                        &param);

  template void
  read_mesh(parallel::DistributedTriangulationBase<3> &triangulation,
            ParameterReader<3>                        &param);

  template void
  load_mesh(parallel::DistributedTriangulationBase<2> &triangulation,
            const std::string                         &filename,
            ParameterReader<2>                        &param);

  template void
  load_mesh(parallel::DistributedTriangulationBase<3> &triangulation,
            const std::string                         &filename,
            ParameterReader<3>                        &param);
} // namespace MeshTools
