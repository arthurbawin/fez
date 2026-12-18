#ifndef POST_PROCESSING_HANDLER_H
#define POST_PROCESSING_HANDLER_H

#include <components_ordering.h>
#include <deal.II/base/table_handler.h>
#include <deal.II/base/timer.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/hp/fe_collection.h>
#include <deal.II/hp/mapping_collection.h>
#include <deal.II/hp/q_collection.h>
#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/data_postprocessor.h>
#include <field_postprocessors.h>
#include <parameter_reader.h>
#include <parameters.h>
#include <post_processing_tools.h>
#include <time_handler.h>

using namespace dealii;

/**
 * This class handles post-processing operations, such as exporting the
 * solution for visualization, or computing forces on boundaries.
 *
 * FIXME: these are quite different, and maybe we should split this class
 */
template <int dim>
class PostProcessingHandler
{
public:
  /**
   * A struct to set up the prefixes and suffixes of the files to be written.
   */
  struct PrefixData
  {
    /**
     * Is this a step of a convergence study with manufactured solutions?
     */
    bool is_convergence_step = false;

    /**
     * Convergence step, if applicable
     */
    unsigned int convergence_step = 0;

    /**
     * Is this a step of a fixed-point mesh adaptation loop?
     */
    bool is_fixed_point_step = false;

    /**
     * Fixed-point step, if applicable
     */
    unsigned int fixed_point_step = 0;

    /**
     * Is this a time subinterval within an unsteady fixed-point mesh adaptation
     * loop?
     */
    bool is_time_subinterval = false;

    /**
     * Time subinterval index, if applicable
     */
    unsigned int interval_index = 0;

    /**
     * Is this a tree-based prerefinement step in an unsteady problem?
     */
    bool is_prerefinement_step = false;

    /**
     * Prerefinement step, if applicable
     */
    unsigned int prerefinement_step = 0;

    /**
     * Append some additional strings to the given prefix or suffix,
     * depending on the stored flags and step counters.
     */
    void append_to_prefix_or_suffix(const Parameters::Output &output_param,
                                    const bool                is_for_pvd,
                                    std::string &prefix_or_suffix) const;
  };

  /**
   * Constructor.
   *
   * This function accepts an empty mesh and dof_handler, so it can be called
   * before read_mesh(...) and dof_handler.distribute_dofs(...), but these
   * functions must be called before calling any visualization-related
   * functions, e.g., before adding data to the underlying DataOut* or
   * outputting fields. Since deal.II's add_data_vector(...) functions already
   * check that the dof_handler is non-empty, this is not checked here.
   */
  PostProcessingHandler(const ComponentOrdering    &ordering,
                        const ParameterReader<dim> &param,
                        const Triangulation<dim>   &triangulation,
                        const DoFHandler<dim>      &dof_handler,
                        const std::vector<std::pair<std::string, unsigned int>>
                          &fields_description);

  /**
   * (Re-)attach a @p triangulation and @p dof_handler to this object.
   *
   * The main use of this function is to keep a single post-processing handler
   * even when the domain is completely remeshed during the simulation, such as
   * when using the transient fixed-point method with metric-based remeshing.
   * In that case, multiple unrelated meshes are used throughout the simulation,
   * and the triangulation and dof handler must be updated accordingly to output
   * the results on each mesh.
   *
   * As for the constructor, this function accepts an empty mesh and/or dof
   * handler, but they will need to be initialized before adding data vectors to
   * this object.
   */
  void
  attach_triangulation_and_dof_handler(const Triangulation<dim> &triangulation,
                                       const DoFHandler<dim>    &dof_handler);

  /**
   * (Re-)create the dof-based postprocessors, stored in field_postprocessors.
   *
   * As for the function above, this function must be called whenever the mesh
   * and dof handler changed, i.e., after mesh adaptation.
   */
  void create_field_postprocessors(const ParameterReader<dim> &param,
                                   const Mapping<dim>         &mapping,
                                   const Quadrature<dim>      &cell_quadrature,
                                   const bool with_moving_mesh);

  /**
   * Add a cell-based vector of data associated to a field with name "name" to
   * the underlying DataOut object. The vector data should have a size equal to
   * the number of mesh elements on this partitions, e.g., by reinit'ing the
   * vector with triangulation.n_active_cells().
   */
  template <typename VectorType>
  void add_cell_data_vector(const VectorType &data, const std::string &name);

  /**
   * Similar as the function above, but for a dof-based vector of data.
   * A vector of names is needed, as for the deal.II function add_data_vector().
   */
  template <typename VectorType>
  void add_dof_data_vector(const VectorType               &data,
                           const std::vector<std::string> &names);

  /**
   * Add a dof-based vector of data to the underlying DataOut. Unlike the
   * function above, here an arbitrary dof_handler can be given, to assign data
   * associated with a different field as the one described by the dof_handler
   * associated with this object.
   *
   * This function simply forwards the call to the deal.II function with the
   * same signature.
   */
  template <typename VectorType>
  void add_data_vector(
    const DoFHandler<dim>          &dof_handler,
    const VectorType               &data,
    const std::vector<std::string> &names,
    const std::vector<DataComponentInterpretation::DataComponentInterpretation>
      &data_component_interpretation);

  /**
   * Output the fields stored in solution, both in the volume and on the
   * prescribed boundary (skin), if any. Also output the fields that were added
   * to the underlying DataOut and/or DataOutFacesOnBoundary by calling the
   * add_*_data_vector functions above.
   *
   * After the fields have been written, the DataOut and DataOutFacesOnBoundary
   * vectors are cleared rightaway, so that one can start the next
   * postprocessing callback by one or more calls to add_*_vector_data.
   *
   * This function already checks whether the volume and/or skin fields should
   * be written for the current time step, according to the prescribed
   * frequency. Thus, it can simply be called without additional checks.
   */
  template <typename VectorType>
  void output_fields(const Mapping<dim> &mapping,
                     const VectorType   &solution,
                     const TimeHandler  &time_handler,
                     const PrefixData   &prefix_data = PrefixData());

  /**
   * Write the .pvd files (volume and skin, if applicable).
   * Should be called at the end of the simulation.
   *
   * If a convergence study with a manufactured solution is being run,
   * a suffix with the current convergence step is appended to the pvd file.
   */
  void write_pvd(const PrefixData &prefix_data = PrefixData()) const;

  /**
   * Calls the postprocess() function for each of the dof-based postprocessor
   * stored in field_postprocessors, and adds the computed data to the
   * underlying DataOut.
   *
   * Some of the fields computed with this function involve a nontrivial compute
   * time (e.g., assemble a mass matrix and rhs, and solve an L2 projection
   * problem). Although they are still much cheaper than the main resolved
   * physics, you might want to set a compute frequency to avoid computing these
   * fields at each time step. To avoid writing visualization files where these
   * fields are present only at the time steps where they were computed,
   * however, their postprocessed field is exported at each step, i.e., the same
   * field is written until it has been computed again, at a time step that
   * matches the prescribed frequency.
   */
  template <typename VectorType>
  void compute_field_postprocessors(
    TimerOutput                   &timer,
    const VectorType              &solution,
    const std::vector<VectorType> &previous_solutions,
    const TimeHandler             &time_handler);

  /**
   * Compute the hydrodynamic forces on the boundary prescribed in the forces
   * postprocessing parameters at the current time step. Adds these forces
   * to the forces table and write the table to the prescribed file if the time
   * step matches the given output frequency.
   *
   * This function is templated to work with both hp and non-hp solvers, and
   * MappingType can be either a Mapping<dim> or a hp::MappingCollection<dim>,
   * and similarly for the face quadrature.
   */
  template <typename VectorType,
            typename MappingType,
            typename FaceQuadratureType>
  void compute_forces(const ComponentOrdering  &ordering,
                      const DoFHandler<dim>    &dof_handler,
                      const MappingType        &mapping,
                      const FaceQuadratureType &face_quadrature,
                      const VectorType         &solution,
                      const TimeHandler        &time_handler);

  /**
   * Compute the mean position of the structure described by the boundary id
   * in the PostProcessing.StructurePosition parameters, add it to a table
   * and write it to file if required.
   *
   * For a cylinder, for instance, this computes the position of the geometric
   * center of the cylinder.
   *
   * This function is templated to work with both hp and non-hp solvers, and
   * MappingType can be either a Mapping<dim> or a hp::MappingCollection<dim>,
   * and similarly for the face quadrature.
   */
  template <typename VectorType,
            typename MappingType,
            typename FaceQuadratureType>
  void
  compute_structure_mean_position(const ComponentOrdering  &ordering,
                                  const DoFHandler<dim>    &dof_handler,
                                  const MappingType        &mapping,
                                  const FaceQuadratureType &face_quadrature,
                                  const VectorType         &solution,
                                  const TimeHandler        &time_handler);

  /**
   * Compute indicators for multiphase computations, namely:
   *
   * - the total volume occupied by each fluid phase,
   * - the position of the center of mass of each phase,
   * - the average velocity in each phase.
   *
   * Each of these quantities can be controlled with the dedicated subsections
   * of the Postprocessing parameters.
   *
   * Limited to two phases for now.
   *
   * This function calls the function with the same name in PostProcessingTools,
   * and handles writing the data to tables and outputting then.
   */
  template <typename VectorType>
  void compute_multiphase_indicators(const ComponentOrdering &ordering,
                                     const DoFHandler<dim>   &dof_handler,
                                     const Mapping<dim>      &mapping,
                                     const Quadrature<dim>   &quadrature,
                                     const VectorType        &solution,
                                     const TimeHandler       &time_handler);

  /**
   * Compute the volume integrals of the finite element variables selected
   * in the field integral postprocessing parameters.
   */
  template <typename VectorType>
  void compute_field_integrals(const Mapping<dim>    &mapping,
                               const Quadrature<dim> &quadrature,
                               const VectorType      &solution,
                               const TimeHandler     &time_handler);

  /**
   * Reset the underlying data and vectors.
   */
  void clear();

  /**
   * Return true if the volume fields should be output at this time step.
   */
  bool should_output_volume_fields(const TimeHandler &time_handler) const
  {
    return output_param.write_results &&
           (time_handler.current_time_iteration %
                output_param.vtu_output_frequency ==
              0 ||
            time_handler.is_finished());
  }

  /**
   * Return true if the skin fields should be output at this time step.
   */
  bool should_output_skin_fields(const TimeHandler &time_handler) const
  {
    return output_param.skin.write_results &&
           (time_handler.current_time_iteration %
                output_param.skin.output_frequency ==
              0 ||
            time_handler.is_finished());
  }

  /**
   * Return true if the forces should be output at this time step.
   */
  bool should_output_forces(const TimeHandler &time_handler) const
  {
    return should_output_postprocessing(time_handler, post_proc_param.forces);
  }

  /**
   * Return true if the structure's mean position should be output at this time
   * step.
   */
  bool should_output_mean_position(const TimeHandler &time_handler) const
  {
    return should_output_postprocessing(time_handler,
                                        post_proc_param.structure_position);
  }

  /**
   * Return the field name of each solution component.
   */
  const std::vector<std::string> &get_field_names() const
  {
    return solution_names;
  }

  /**
   * Return the data interpretation of each solution component (scalar, part of
   * vector, or part of tensor).
   */
  const std::vector<DataComponentInterpretation::DataComponentInterpretation> &
  get_component_interpretations() const
  {
    return data_component_interpretation;
  }

  /**
   * Write the forces table to stream.
   */
  void write_forces(std::ostream &out = std::cout) const;

  // Optional discrete reaction provider for solvers with an eliminated trace.
  std::function<Tensor<1, dim>(types::boundary_id)> interface_reaction;

  /**
   * Write the structure mean position table to stream.
   */
  void write_structure_mean_position(std::ostream &out = std::cout) const;

private:
  /**
   * Returns a unique pointer to a newly created object deriving from
   * PostprocessofAtDofBase.
   * The exact derived class of the created object is determined by both @p type
   * and the associated parameters in param.postprocessing.
   */
  std::unique_ptr<PostProcessingTools::PostprocessorAtDofBase<dim>>
  create_field_postprocessor(
    const PostProcessingTools::PostprocessorAtDofTypes type,
    const ParameterReader<dim>                        &param,
    const Mapping<dim>                                &mapping,
    const Quadrature<dim>                             &cell_quadrature,
    const bool                                         with_moving_mesh);

  /**
   * Return true if the passed postprocessing should be output at this time
   * step.
   */
  bool should_output_postprocessing(
    const TimeHandler                                    &time_handler,
    const Parameters::PostProcessing::PostProcessingFile &postproc_file) const
  {
    return postproc_file.enable && postproc_file.write_results &&
           (time_handler.current_time_iteration %
                postproc_file.output_frequency ==
              0 ||
            time_handler.is_finished());
  }

  /**
   * Return true if the passed dof-based postprocessing should be computed at
   * this time step.
   */
  bool should_compute_postprocessing(
    const TimeHandler                                    &time_handler,
    const Parameters::PostProcessing::PostProcessingBase &postprocessing) const
  {
    return postprocessing.enable and (time_handler.current_time_iteration %
                                          postprocessing.output_frequency ==
                                        0 ||
                                      time_handler.is_finished());
  }

  /**
   * Output the volume fields for visualization. This includes the fields
   * in the passed @p solution vector, the subdomain (partition) IDs and
   * the additional data that were added with add_cell_data_vector and/or
   * add_dof_data_vector.
   */
  template <typename VectorType>
  void output_volume_fields(const Mapping<dim> &mapping,
                            const VectorType   &solution,
                            const TimeHandler  &time_handler,
                            const PrefixData   &prefix_data);

  /**
   * Output the fields defined on the skin for visualization. This includes
   * the same fields as in output_volume_fields, with additionally the slice
   * indices, if the boundary associated to the skin was sliced.
   */
  template <typename VectorType>
  void output_skin_fields(const Mapping<dim> &mapping,
                          const VectorType   &solution,
                          const TimeHandler  &time_handler,
                          const PrefixData   &prefix_data);

  /**
   * Add the computed forces to the passed table with required formatting.
   * For stress-vector forces, optional contributions append Fx_pressure,
   * Fx_viscous (and the other components), keeping the total force columns.
   */
  void
  add_force_to_table(const Tensor<1, dim>    &forces,
                     const TimeHandler       &time_handler,
                     TableHandler            &force_table,
                     const types::boundary_id boundary_id,
                     const unsigned int i_slice = numbers::invalid_unsigned_int,
                     const Tensor<1, dim> *pressure_force = nullptr,
                     const Tensor<1, dim> *viscous_force  = nullptr);

  /**
   * Add the computed position of the structure's geometric center to the passed
   * table with required formatting.
   */
  void add_position_to_table(const Tensor<1, dim>    &center_position,
                             const TimeHandler       &time_handler,
                             TableHandler            &position_table,
                             const types::boundary_id boundary_id);

  /**
   * Add data available for each fluid phase to @p table, according to the
   * options stored in @p pp_param.
   *
   * Only handles two phases.
   */
  template <typename DataType>
  void add_multiphase_data_to_table(
    const std::array<DataType, 2>                        &data_for_phases,
    const TimeHandler                                    &time_handler,
    TableHandler                                         &table,
    const Parameters::PostProcessing::PostProcessingFile &pp_param);

  /**
   * Write the given table to the out stream.
   */
  void write_table(
    std::ostream                                         &out,
    const TableHandler                                   &table,
    const Parameters::PostProcessing::PostProcessingFile &postproc_file) const;

  /**
   * Assign a slice index to the faces on the sliced boundary.
   */
  void create_slices();

private:
  const ComponentOrdering &ordering;

  const Parameters::PostProcessing          &post_proc_param;
  const Parameters::Output                  &output_param;
  const Parameters::PhysicalProperties<dim> &physical_properties;
  const Parameters::MMS                     &mms_param;
  const Parameters::FiniteElements<dim>     &fe_param;

  ObserverPointer<const Triangulation<dim>, PostProcessingHandler<dim>>
    triangulation;
  ObserverPointer<const DoFHandler<dim>, PostProcessingHandler<dim>>
    dof_handler;

  MPI_Comm           mpi_communicator;
  const unsigned int mpi_rank;

  std::unique_ptr<DataOut<dim>> data_out;
  std::unique_ptr<PostProcessingTools::DataOutFacesOnBoundary<dim>>
    data_out_skin;

  // Name and component interpretation of the fields to write
  std::vector<std::string> solution_names;
  std::vector<DataComponentInterpretation::DataComponentInterpretation>
    data_component_interpretation;

  // The times and names of the pvtu files in the pvd file
  std::vector<std::pair<double, std::string>> visualization_times_and_names;
  std::vector<std::pair<double, std::string>>
    visualization_times_and_names_skin;
  std::vector<std::pair<double, std::string>>
    prerefinements_pseudotimes_and_names;
  std::vector<std::pair<double, std::string>>
    prerefinements_pseudotimes_and_names_skin;

  // Subdomain (partition) IDs
  Vector<float> subdomains;

  // Postprocessors derived from deal.II's DataPostprocessor,
  // which evaluate a postprocessed quantity directly at the visualization nodes
  std::vector<std::unique_ptr<DataPostprocessor<dim>>> postprocessors;

  // Postprocessors derived from PostprocessorAtDofBase, which compute a field
  // defined at the dofs. These dofs are typically different from the dofs of
  // the main solver's dof_handler
  std::map<PostProcessingTools::PostprocessorAtDofTypes,
           std::unique_ptr<PostProcessingTools::PostprocessorAtDofBase<dim>>>
    field_postprocessors;

  // Forces on the prescribed boundary, and on each slice if enabled
  TableHandler  forces_table;
  Vector<float> slice_indices;
  TableHandler  forces_table_per_slice;
  // Independent histories for the second method in combined output mode.
  TableHandler forces_table_lagrange;
  TableHandler forces_table_per_slice_lagrange;

  // The position of the geometric center (average) of the structure,
  // if solving a fluid-structure interaction problem
  TableHandler structure_mean_position_table;

  // Volume integrals of the selected finite element variables
  std::map<SolverInfo::VariableType, TableHandler> field_integral_tables;

  // For multiphase flows: volume occupied by each phase
  TableHandler volume_of_phases;

  // For multiphase flows: center of mass of each phase
  TableHandler center_of_mass_phases;

  // For multiphase flows: average velocity in each phase
  TableHandler average_velocity_phases;
};

/* ---------------- Template functions ----------------- */

template <int dim>
void PostProcessingHandler<dim>::PrefixData::append_to_prefix_or_suffix(
  const Parameters::Output &output_param,
  const bool                is_for_pvd,
  std::string              &prefix_or_suffix) const
{
  if (is_convergence_step)
    prefix_or_suffix += "_convergence_step_" + std::to_string(convergence_step);

  if (is_fixed_point_step)
    if (!output_param.fixed_point.single_pvd)
      prefix_or_suffix += "_fp_" + std::to_string(fixed_point_step);

  // The interval index should not be written in the name of the pvd file
  if (!is_for_pvd)
    if (is_time_subinterval)
      prefix_or_suffix += "_int_" + std::to_string(interval_index);

  if (is_prerefinement_step)
    prefix_or_suffix +=
      is_for_pvd ? "_prerefinement_steps" :
                   "_prerefinement_step_" + std::to_string(prerefinement_step);
}

template <int dim>
template <typename VectorType>
void PostProcessingHandler<dim>::add_cell_data_vector(const VectorType  &data,
                                                      const std::string &name)
{
  data_out->add_data_vector(data, name, DataOut<dim>::type_cell_data);
}

template <int dim>
template <typename VectorType>
void PostProcessingHandler<dim>::add_dof_data_vector(
  const VectorType               &data,
  const std::vector<std::string> &names)
{
  data_out->add_data_vector(data,
                            names,
                            DataOut<dim>::type_dof_data,
                            data_component_interpretation);
}

template <int dim>
template <typename VectorType>
void PostProcessingHandler<dim>::add_data_vector(
  const DoFHandler<dim>          &dof_handler,
  const VectorType               &data,
  const std::vector<std::string> &names,
  const std::vector<DataComponentInterpretation::DataComponentInterpretation>
    &component_interpretation)
{
  // Simply forward the call to the deal.II function
  data_out->add_data_vector(dof_handler, data, names, component_interpretation);
}

template <int dim>
template <typename VectorType>
void PostProcessingHandler<dim>::output_fields(const Mapping<dim> &mapping,
                                               const VectorType   &solution,
                                               const TimeHandler  &time_handler,
                                               const PrefixData   &prefix_data)
{
  // Get the partitions only once
  if (subdomains.size() == 0)
  {
    Assert(
      triangulation->n_active_cells() > 0,
      ExcMessage(
        "Cannot create subdomains vector because triangulation is empty."));
    subdomains.reinit(triangulation->n_active_cells());
    for (unsigned int i = 0; i < subdomains.size(); ++i)
      subdomains(i) = triangulation->locally_owned_subdomain();
  }

  // Compute slices indices once
  if (post_proc_param.slices.enable && slice_indices.size() == 0)
    create_slices();

  // Export fields in volume
  if (should_output_volume_fields(time_handler))
    output_volume_fields(mapping, solution, time_handler, prefix_data);

  // Export fields on prescribed boundary (skin)
  if (should_output_skin_fields(time_handler))
    output_skin_fields(mapping, solution, time_handler, prefix_data);

  if (mpi_rank == 0 && (should_output_volume_fields(time_handler) ||
                        should_output_skin_fields(time_handler)))
    write_pvd(prefix_data);
}

template <int dim>
template <typename VectorType>
void PostProcessingHandler<dim>::output_volume_fields(
  const Mapping<dim> &mapping,
  const VectorType   &solution,
  const TimeHandler  &time_handler,
  const PrefixData   &prefix_data)
{
  data_out->add_data_vector(solution,
                            solution_names,
                            DataOut<dim>::type_dof_data,
                            data_component_interpretation);
  data_out->add_data_vector(subdomains, "subdomain");

  // Output all the DataPostprocessors
  for (const auto &postprocessor : postprocessors)
    data_out->add_data_vector(solution, *postprocessor);

  data_out->build_patches(mapping,
                          output_param.n_subdivisions,
                          DataOut<dim>::CurvedCellRegion::curved_inner_cells);

  std::string prefix = output_param.output_prefix;
  prefix_data.append_to_prefix_or_suffix(output_param, false, prefix);

  const std::string pvtu_file =
    data_out->write_vtu_with_pvtu_record(output_param.output_dir,
                                         prefix,
                                         time_handler.current_time_iteration,
                                         mpi_communicator,
                                         2,
                                         output_param.n_vtu_groups);

  if (prefix_data.is_prerefinement_step)
    prerefinements_pseudotimes_and_names.emplace_back(
      static_cast<double>(prefix_data.prerefinement_step), pvtu_file);
  else
  {
    /**
     * When using more than one time subinterval, we currently output at the end
     * of an interval the solution on both the previous and current interval, to
     * assess the quality of the solution transfer between meshes. These
     * solutions are associated with the same time, and ParaView does not seem
     * to show both solutions if the "timestep" in the same in the .pvd file.
     * The "part" keyword does not seem to help either.
     *
     * Instead, the timestep at the beginning of an interval is set to t +
     * epsilon.
     */
    double current_time = time_handler.current_time;
    if (output_param.fixed_point.show_solution_transfer)
      if (prefix_data.is_time_subinterval && prefix_data.interval_index > 0 &&
          time_handler.current_time_iteration_in_interval == 0)
      {
        const double eps = 1e-12;
        // Make sure the time step is greater than this epsilon, just in case
        Assert(time_handler.get_current_timestep() > eps, ExcInternalError());
        current_time += eps;
      }

    /**
     * If steady, use time step counter as pseudo-time,
     * otherwise use current time.
     */
    visualization_times_and_names.emplace_back(
      time_handler.is_steady() ?
        static_cast<double>(time_handler.current_time_iteration) :
        current_time,
      pvtu_file);
  }

  data_out->clear_data_vectors();
}

template <int dim>
template <typename VectorType>
void PostProcessingHandler<dim>::output_skin_fields(
  const Mapping<dim> &mapping,
  const VectorType   &solution,
  const TimeHandler  &time_handler,
  const PrefixData   &prefix_data)
{
  // build_patches is not (yet) implemented for DataOutFaces in hp context
  AssertThrow(
    !dof_handler->has_hp_capabilities(),
    ExcMessage(
      "\nYou are using a solver with hp capabilities (i.e., "
      "incompressible_ns_lambda or fsi), and you are also trying "
      "to export results on a boundary (with the \"skin\" "
      "subsection). Unfortunately, this feature is currently not yet "
      "implemented in deal.II when using structures with hp capabilities. "
      "Exportation on a skin is supported with the other non-hp solvers."));

  data_out_skin->add_data_vector(solution,
                                 solution_names,
                                 DataOutFaces<dim>::type_dof_data,
                                 data_component_interpretation);
  data_out_skin->add_data_vector(subdomains, "subdomain");
  if (post_proc_param.slices.enable)
  {
    data_out_skin->add_data_vector(slice_indices,
                                   "slice_index",
                                   DataOutFaces<dim>::type_cell_data);
  }
  data_out_skin->build_patches(mapping, output_param.n_subdivisions);

  std::string prefix =
    output_param.output_prefix + "_" + output_param.skin.output_prefix;
  prefix_data.append_to_prefix_or_suffix(output_param, false, prefix);

  const std::string pvtu_file = data_out_skin->write_vtu_with_pvtu_record(
    output_param.output_dir,
    prefix,
    time_handler.current_time_iteration,
    mpi_communicator,
    2,
    output_param.n_vtu_groups);

  if (prefix_data.is_prerefinement_step)
    prerefinements_pseudotimes_and_names_skin.emplace_back(
      static_cast<double>(prefix_data.prerefinement_step), pvtu_file);
  else
  {
    /**
     * When using more than one time subinterval, we currently output at the end
     * of an interval the solution on both the previous and current interval, to
     * assess the quality of the solution transfer between meshes. These
     * solutions are associated with the same time, and ParaView does not seem
     * to show both solutions if the "timestep" in the same in the .pvd file.
     * The "part" keyword does not seem to help either.
     *
     * Instead, the timestep at the beginning of an interval is set to t +
     * epsilon.
     */
    double current_time = time_handler.current_time;
    if (output_param.fixed_point.show_solution_transfer)
      if (prefix_data.is_time_subinterval && prefix_data.interval_index > 0 &&
          time_handler.current_time_iteration_in_interval == 0)
      {
        const double eps = 1e-12;
        // Make sure the time step is greater than this epsilon, just in case
        Assert(time_handler.get_current_timestep() > eps, ExcInternalError());
        current_time += eps;
      }

    /**
     * If steady, use time step counter as pseudo-time,
     * otherwise use current time.
     */
    visualization_times_and_names_skin.emplace_back(
      time_handler.is_steady() ?
        static_cast<double>(time_handler.current_time_iteration) :
        current_time,
      pvtu_file);
  }

  data_out_skin->clear_data_vectors();
}

template <int dim>
template <typename VectorType,
          typename MappingType,
          typename FaceQuadratureType>
void PostProcessingHandler<dim>::compute_forces(
  const ComponentOrdering  &ordering,
  const DoFHandler<dim>    &dof_handler,
  const MappingType        &mapping,
  const FaceQuadratureType &face_quadrature,
  const VectorType         &solution,
  const TimeHandler        &time_handler)
{
  const auto &forces_param = post_proc_param.forces;
  using Forces             = Parameters::PostProcessing::Forces;

  const bool both_methods =
    forces_param.method == Forces::ComputationMethod::both;
  if (both_methods && !interface_reaction)
    AssertThrow(ordering.l_lower != numbers::invalid_unsigned_int,
                ExcMessage("Computing both forces requires a Lagrange "
                           "multiplier variable."));

  std::vector<Forces::ComputationMethod> methods;
  if (both_methods)
    methods = {Forces::ComputationMethod::stress_vector,
               interface_reaction ? Forces::ComputationMethod::nodal_reaction :
                                    Forces::ComputationMethod::lagrange_multiplier};
  else
    methods = {forces_param.method};

  for (const auto computation_method : methods)
  {
    const bool second_method =
      both_methods &&
      computation_method != Forces::ComputationMethod::stress_vector;
    auto &force_table = second_method ? forces_table_lagrange : forces_table;
    auto &slice_table =
      second_method ? forces_table_per_slice_lagrange : forces_table_per_slice;
    std::string method = "";

    // Local face forces, retained for each boundary to compute its slices.
    std::vector<Tensor<1, dim>> force_per_face(
      dof_handler.get_triangulation().n_faces());

    // Decompose only forces requested through the stress-vector method.
    const bool split_stress =
      computation_method == Forces::ComputationMethod::stress_vector;
    std::vector<Tensor<1, dim>> pressure_per_face(
      split_stress ? force_per_face.size() : 0);
    std::vector<Tensor<1, dim>> viscous_per_face(
      split_stress ? force_per_face.size() : 0);

    const auto compute_stress = [&](const types::boundary_id     boundary_id,
                                    std::vector<Tensor<1, dim>> &face_forces) {
      return PostProcessingTools::compute_forces_on_boundary(
        dof_handler,
        mapping,
        face_quadrature,
        solution,
        boundary_id,
        FEValuesExtractors::Vector(ordering.u_lower),
        FEValuesExtractors::Scalar(ordering.p_lower),
        physical_properties.fluids[0].density,
        physical_properties.fluids[0].dynamic_viscosity,
        face_forces,
        &pressure_per_face,
        &viscous_per_face);
    };

    const auto compute_on_boundary =
      [&](const types::boundary_id     boundary_id,
          std::vector<Tensor<1, dim>> &force_per_face) {
        Tensor<1, dim> forces;
        switch (computation_method)
        {
          case Forces::ComputationMethod::stress_vector:
          {
            method = "stress_vector";
            /**
             * Depending on the model solved in each solver, the pressure is
             * scaled by either the fluid density, or is modified (in the
             * Cahn-Hilliard solver), and must be postprocessed to recover the
             * true pressure for force evaluation.
             *
             * FIXME1: the pressure scale below currently handles only the NS
             * solvers. Each solver should provide a routine to recover the true
             * pressure
             *
             * FIXME2: we must take the density and viscosity of the mixture for
             * CHNS solvers
             */

            AssertThrow(
              !ordering.has_variable(SolverInfo::VariableType::phase_tracer),
              ExcMessage(
                "Force computation must be modified for the Cahn-Hilliard "
                "solver. It must recover the true pressure from the computed "
                "one, and use the density and viscosity of the mixture."));

            forces = compute_stress(boundary_id, force_per_face);
            break;
          }
          case Forces::ComputationMethod::nodal_reaction:
          {
            AssertThrow(interface_reaction,
                        ExcMessage("Nodal reactions require reaction-coupled FSI."));
            AssertThrow(!post_proc_param.slices.enable ||
                          !post_proc_param.slices.compute_forces_on_slices,
                        ExcMessage("Nodal reactions do not define face slices."));
            method = "nodal_reaction";
            forces = interface_reaction(boundary_id);
            break;
          }
          case Forces::ComputationMethod::lagrange_multiplier:
          {
            method = "lagrange_multiplier";
            AssertThrow(ordering.l_lower != numbers::invalid_unsigned_int,
                        ExcMessage(
                          "Cannot compute forces with a Lagrange multiplier "
                          "because the chosen solver does not have a Lagrange "
                          "multiplier variable."));

            const FEValuesExtractors::Vector lambda_extractor(ordering.l_lower);
            const double rho = physical_properties.fluids[0].density;
            forces           = PostProcessingTools::
              compute_forces_on_boundary_with_lagrange_multiplier(
                dof_handler,
                mapping,
                face_quadrature,
                solution,
                boundary_id,
                lambda_extractor,
                rho,
                force_per_face);
            break;
          }
          default:
            DEAL_II_NOT_IMPLEMENTED();
        }
        return forces;
      };

    std::map<types::boundary_id, Tensor<1, dim>> forces_per_boundary;
    for (const auto id : forces_param.boundary_ids)
      forces_per_boundary.emplace(id, compute_on_boundary(id, force_per_face));

    if (forces_param.verbosity == Parameters::Verbosity::verbose &&
        mpi_rank == 0)
    {
      std::ios::fmtflags old_flags     = std::cout.flags();
      unsigned int       old_precision = std::cout.precision();

      std::vector<std::string> dim_str = {"x", "y", "z"};
      std::cout << std::scientific << std::setprecision(forces_param.precision)
                << std::showpos << std::endl;
      for (const auto &[id, force] : forces_per_boundary)
      {
        std::cout << "Forces on boundary with id " << id
                  << " computed with method : " << method << std::endl;
        for (unsigned int d = 0; d < dim; ++d)
          std::cout << "F" + dim_str[d] << " = " << force[d] << std::endl;
      }

      std::cout.precision(old_precision);
      std::cout.flags(old_flags);
    }

    const std::string method_suffix = both_methods ? "_" + method : "";

    // Add forces to forces table and write if time step matches frequency
    {
      for (const auto &[id, force] : forces_per_boundary)
      {
        Tensor<1, dim> pressure_local, viscous_local;
        if (split_stress)
          for (const auto &cell : dof_handler.active_cell_iterators())
            if (cell->is_locally_owned())
              for (const auto &face : cell->face_iterators())
                if (face->at_boundary() && face->boundary_id() == id)
                {
                  pressure_local += pressure_per_face[face->index()];
                  viscous_local += viscous_per_face[face->index()];
                }
        const auto pressure =
          split_stress ?
            Utilities::MPI::sum(pressure_local,
                                dof_handler.get_mpi_communicator()) :
            Tensor<1, dim>();
        const auto viscous =
          split_stress ?
            Utilities::MPI::sum(viscous_local,
                                dof_handler.get_mpi_communicator()) :
            Tensor<1, dim>();
        add_force_to_table(force,
                           time_handler,
                           force_table,
                           id,
                           numbers::invalid_unsigned_int,
                           split_stress ? &pressure : nullptr,
                           split_stress ? &viscous : nullptr);
      }

      if (mpi_rank == 0 && should_output_forces(time_handler))
      {
        std::ofstream outfile(output_param.output_dir +
                              post_proc_param.forces.output_prefix +
                              method_suffix + ".txt");
        write_table(outfile, force_table, post_proc_param.forces);
      }
    }

    // Compute forces on each slice of given boundary
    const auto &slices_param = post_proc_param.slices;
    if (slices_param.enable && slices_param.compute_forces_on_slices)
    {
      for (const auto id : slices_param.boundary_ids)
      {
        std::vector<Tensor<1, dim>> forces_per_slice_local(
          slices_param.n_slices);
        std::vector<Tensor<1, dim>> forces_per_slice(slices_param.n_slices);
        std::vector<Tensor<1, dim>> pressure_local(slices_param.n_slices);
        std::vector<Tensor<1, dim>> viscous_local(slices_param.n_slices);

        for (const auto &cell : dof_handler.active_cell_iterators())
          if (cell->is_locally_owned())
            for (const auto &face : cell->face_iterators())
              if (face->at_boundary() && face->boundary_id() == id)
              {
                AssertIndexRange(face->user_index(), slices_param.n_slices);
                forces_per_slice_local[face->user_index()] +=
                  force_per_face[face->index()];
                if (split_stress)
                {
                  pressure_local[face->user_index()] +=
                    pressure_per_face[face->index()];
                  viscous_local[face->user_index()] +=
                    viscous_per_face[face->index()];
                }
              }

        for (unsigned int i = 0; i < slices_param.n_slices; ++i)
        {
          forces_per_slice[i] =
            Utilities::MPI::sum(forces_per_slice_local[i],
                                dof_handler.get_mpi_communicator());
          const auto pressure =
            split_stress ?
              Utilities::MPI::sum(pressure_local[i],
                                  dof_handler.get_mpi_communicator()) :
              Tensor<1, dim>();
          const auto viscous =
            split_stress ?
              Utilities::MPI::sum(viscous_local[i],
                                  dof_handler.get_mpi_communicator()) :
              Tensor<1, dim>();
          add_force_to_table(forces_per_slice[i],
                             time_handler,
                             slice_table,
                             id,
                             i,
                             split_stress ? &pressure : nullptr,
                             split_stress ? &viscous : nullptr);
        }

        if (forces_param.verbosity == Parameters::Verbosity::verbose &&
            mpi_rank == 0)
        {
          std::ios::fmtflags old_flags     = std::cout.flags();
          unsigned int       old_precision = std::cout.precision();

          std::vector<std::string> dim_str = {"x", "y", "z"};
          std::cout << std::scientific
                    << std::setprecision(forces_param.precision) << std::showpos
                    << std::endl;
          std::cout << "Forces per slice on boundary with id " << id << ":"
                    << std::endl;
          for (unsigned int i = 0; i < slices_param.n_slices; ++i)
          {
            std::cout << "Slice " << i << ": ";
            for (unsigned int d = 0; d < dim; ++d)
              std::cout << "F" + dim_str[d] << " = " << forces_per_slice[i][d]
                        << "\t";
            std::cout << std::endl;
          }

          std::cout.precision(old_precision);
          std::cout.flags(old_flags);
        }

        // Check that sum of forces on slices is the force on boundary
        {
          Tensor<1, dim> sum_slices;
          for (const auto &f : forces_per_slice)
            sum_slices += f;

          AssertThrow((forces_per_boundary.at(id) - sum_slices).norm_square() <
                        1e-14,
                      ExcMessage(
                        "Sum of forces on slices does not match the total "
                        "forces on this boundary"));
        }
      }

      // Write to file
      if (mpi_rank == 0 &&
          should_output_postprocessing(time_handler, slices_param))
      {
        std::ofstream slices_outfile(
          output_param.output_dir + post_proc_param.forces.output_prefix +
          method_suffix + "_" + slices_param.output_prefix + ".txt");
        write_table(slices_outfile, slice_table, post_proc_param.forces);
      }
    }
  }
}

template <int dim>
template <typename VectorType>
void PostProcessingHandler<dim>::compute_field_postprocessors(
  TimerOutput                   &timer,
  const VectorType              &solution,
  const std::vector<VectorType> &previous_solutions,
  const TimeHandler             &time_handler)
{
  // Loop over all recorded field postprocessors
  for (const auto &[type, postprocessor_param_ptr] :
       post_proc_param.field_postprocessors)
    if (postprocessor_param_ptr->enable)
    {
      // Postprocess the solution and add data to DataOut
      const auto &ptr = field_postprocessors.at(type);
      if (ptr && should_output_volume_fields(time_handler))
      {
        if (should_compute_postprocessing(time_handler,
                                          *postprocessor_param_ptr))
        {
          TimerOutput::Scope t(timer,
                               "Compute " +
                                 PostProcessingTools::to_string(type));
          ptr->postprocess(solution, previous_solutions, time_handler);
        }

        // Always write the last computed field to the visualization file, to
        // avoid alternating between frames with and without this field if the
        // compute frequency is > 1.
        ptr->add_data(*this);
      }
    }
}

template <int dim>
template <typename VectorType,
          typename MappingType,
          typename FaceQuadratureType>
void PostProcessingHandler<dim>::compute_structure_mean_position(
  const ComponentOrdering  &ordering,
  const DoFHandler<dim>    &dof_handler,
  const MappingType        &mapping,
  const FaceQuadratureType &face_quadrature,
  const VectorType         &solution,
  const TimeHandler        &time_handler)
{
  AssertThrow(ordering.x_lower != numbers::invalid_unsigned_int,
              ExcMessage("Cannot compute structure position because this "
                         "solver does not have a mesh position variable"));

  const FEValuesExtractors::Vector position_extractor(ordering.x_lower);

  const auto &position_param = post_proc_param.structure_position;
  for (const auto id : position_param.boundary_ids)
  {
    const Tensor<1, dim> mean_position =
      PostProcessingTools::compute_vector_mean_value_on_boundary(
        mapping,
        dof_handler,
        face_quadrature,
        solution,
        id,
        position_extractor);

    if (position_param.verbosity == Parameters::Verbosity::verbose &&
        mpi_rank == 0)
    {
      std::ios::fmtflags old_flags     = std::cout.flags();
      unsigned int       old_precision = std::cout.precision();

      std::vector<std::string> dim_str = {"x", "y", "z"};
      std::cout << std::scientific
                << std::setprecision(position_param.precision) << std::showpos
                << std::endl;
      std::cout << "Mean position (geometric center) on boundary with id " << id
                << ":" << std::endl;
      for (unsigned int d = 0; d < dim; ++d)
        std::cout << dim_str[d] << " = " << mean_position[d] << std::endl;

      std::cout.precision(old_precision);
      std::cout.flags(old_flags);
    }

    // Add the boundary mean position to the output table.
    add_position_to_table(mean_position,
                          time_handler,
                          structure_mean_position_table,
                          id);
  }
  if (mpi_rank == 0 && should_output_mean_position(time_handler))
  {
    std::ofstream outfile(output_param.output_dir +
                          post_proc_param.structure_position.output_prefix +
                          ".txt");
    write_table(outfile,
                structure_mean_position_table,
                post_proc_param.structure_position);
  }
}

template <int dim>
template <typename VectorType>
void PostProcessingHandler<dim>::compute_field_integrals(
  const Mapping<dim>    &mapping,
  const Quadrature<dim> &quadrature,
  const VectorType      &solution,
  const TimeHandler     &time_handler)
{
  const auto &integral_param = post_proc_param.field_integral;
  for (const auto variable : integral_param.variables)
  {
    const auto variable_name = SolverInfo::to_string(variable);
    Assert(ordering.has_variable(variable),
           ExcMessage("Cannot compute the integral of " + variable_name +
                      " because this solver does not have that variable"));

    const auto compute_and_store = [&](const auto &extractor) {
      const auto integral = PostProcessingTools::compute_field_integral(
        *dof_handler, mapping, quadrature, solution, extractor);
      if (mpi_rank != 0)
        return;

      if (integral_param.verbosity == Parameters::Verbosity::verbose)
      {
        const std::ios::fmtflags old_flags     = std::cout.flags();
        const auto               old_precision = std::cout.precision();
        std::cout << std::scientific << std::showpos
                  << std::setprecision(integral_param.precision)
                  << "Integral of " << variable_name << ": " << integral
                  << std::endl;
        std::cout.precision(old_precision);
        std::cout.flags(old_flags);
      }

      auto &table = field_integral_tables[variable];
      table.add_value("time", time_handler.current_time);
      const auto add_component = [&](const std::string &name,
                                     const double       value) {
        table.add_value(name, value);
        table.set_precision(name, integral_param.precision);
        table.set_scientific(name, true);
      };
      if constexpr (std::is_same_v<std::decay_t<decltype(integral)>, double>)
        add_component(variable_name, integral);
      else
      {
        const std::array<std::string, 3> axes = {{"x", "y", "z"}};
        for (unsigned int d = 0; d < dim; ++d)
          add_component(variable_name + "_" + axes[d], integral[d]);
      }

      // Accumulate every time step; the frequency only controls file output.
      if (should_output_postprocessing(time_handler, integral_param))
      {
        std::ofstream outfile(output_param.output_dir +
                              integral_param.output_prefix + "_" +
                              variable_name + ".txt");
        write_table(outfile, table, integral_param);
      }
    };

    if (ordering.is_scalar(variable))
      compute_and_store(ordering.get_scalar_extractor(variable));
    else if (ordering.is_vector(variable))
      compute_and_store(ordering.get_vector_extractor(variable));
    else
      DEAL_II_NOT_IMPLEMENTED();
  }
}

template <int dim>
template <typename VectorType>
void PostProcessingHandler<dim>::compute_multiphase_indicators(
  const ComponentOrdering &ordering,
  const DoFHandler<dim>   &dof_handler,
  const Mapping<dim>      &mapping,
  const Quadrature<dim>   &quadrature,
  const VectorType        &solution,
  const TimeHandler       &time_handler)
{
  const auto &vol_param = post_proc_param.chns_volumes;
  const auto &cm_param  = post_proc_param.chns_center_mass;
  const auto &vel_param = post_proc_param.chns_avg_velocity;

  if (!(vol_param.enable or cm_param.enable or vel_param.enable))
    return;

  constexpr int                        n_phases = 2;
  std::array<double, n_phases>         phase_volumes;
  std::array<Tensor<1, dim>, n_phases> phase_center_of_mass;
  std::array<Tensor<1, dim>, n_phases> phase_average_velocity;

  PostProcessingTools::compute_multiphase_indicators<dim, n_phases, VectorType>(
    post_proc_param,
    ordering,
    dof_handler,
    mapping,
    quadrature,
    solution,
    phase_volumes,
    phase_center_of_mass,
    phase_average_velocity);

  // Lambda function to announce the computed quantities, add them to table and
  // write the table to file
  auto do_postprocessing =
    [&](const auto &data, const auto &msg, auto &table, const auto &param) {
      if (!param.enable)
        return;

      if (param.verbosity == Parameters::Verbosity::verbose)
      {
        std::cout << std::setprecision(param.precision);
        std::cout << msg << " 0:" << data[0] << std::endl;
        std::cout << msg << " 1:" << data[1] << std::endl;
      }

      add_multiphase_data_to_table(data, time_handler, table, param);

      if (should_output_postprocessing(time_handler, param))
      {
        std::ofstream outfile(output_param.output_dir + param.output_prefix +
                              ".txt");
        write_table(outfile, table, param);
      }
    };

  // Add to tables and write
  if (mpi_rank == 0)
  {
    // Save std::cout flags
    std::ios::fmtflags old_flags     = std::cout.flags();
    unsigned int       old_precision = std::cout.precision();
    std::cout << std::scientific << std::showpos;

    do_postprocessing(phase_volumes,
                      "Volume of phase ",
                      volume_of_phases,
                      vol_param);

    do_postprocessing(phase_center_of_mass,
                      "Center of mass of phase ",
                      center_of_mass_phases,
                      cm_param);

    do_postprocessing(phase_average_velocity,
                      "Average velocity in phase ",
                      average_velocity_phases,
                      vel_param);

    // Restore flags
    std::cout.precision(old_precision);
    std::cout.flags(old_flags);
  }
}

#endif
