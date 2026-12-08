#ifndef POST_PROCESSING_HANDLER_H
#define POST_PROCESSING_HANDLER_H

#include <boost/serialization/map.hpp>
#include <boost/serialization/string.hpp>
#include <boost/serialization/utility.hpp>
#include <boost/serialization/vector.hpp>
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
 * Keys of the postprocessing tables stored in a PostProcessingHandler, to
 * write a table with PostProcessingHandler::write_table().
 */
namespace PostProcessingTables
{
  inline const std::string forces                = "forces";
  inline const std::string forces_per_slice      = "forces_per_slice";
  inline const std::string structure_position    = "structure_position";
  inline const std::string phase_volumes         = "phase_volumes";
  inline const std::string phase_centers_of_mass = "phase_centers_of_mass";
  inline const std::string phase_average_velocities =
    "phase_average_velocities";

  /**
   * Key of the table of the volume integrals of @p variable.
   */
  inline std::string field_integral(const SolverInfo::VariableType variable)
  {
    return "field_integral_" + SolverInfo::to_string(variable);
  }
} // namespace PostProcessingTables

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
   * Save or load this object for checkpoint/restart. The following data are
   * serialized:
   *
   *  - postprocessing tables
   *  - records of the .pvd files
   *
   * The other class members (DataOut objects, postprocessors, slice indices,
   * etc.) are not serialized, and are recreated on restart.
   */
  template <class Archive>
  void serialize(Archive &ar, const unsigned int version);

  /**
   * Clear the data serialized by serialize(). This is used when a simulation
   * restarted from a checkpoint is a new simulation, whose postprocessing
   * starts from scratch, see TimeHandler::continues_checkpointed_simulation().
   */
  void clear_serialized_data();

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
   * Add the quasi-incompressible CHNS domain integrals to the "chns
   * conservation", "chns energy" and "chns phase energy" tables, and write
   * them if requested. The first processed state is the reference for the
   * changes in mass, phase integral and energy.
   */
  void process_chns_integrals(const PostProcessingTools::CHNSIntegralData &data,
                              const TimeHandler &time_handler);

  /**
   * Return true if the reference state of the CHNS tables is set.
   */
  bool has_chns_reference() const { return chns_reference_initialized; }

  /**
   * Return true if the phase-energy table needs a sample at this iteration.
   * This allows enabling this output at a checkpoint restart without adding
   * the restart snapshot twice to the other CHNS tables.
   */
  bool needs_chns_phase_energy(const TimeHandler &time_handler) const
  {
    return post_proc_param.chns_phase_energy.enable &&
           chns_phase_energy_last_iteration !=
             time_handler.current_time_iteration;
  }

  /**
   * Save/load the CHNS tables and their reference state in a sidecar file
   * <checkpoint_prefix>.postprocessing, which leaves the solution checkpoint
   * format unchanged. A missing sidecar on restart starts a new reference.
   */
  void save_checkpoint_state(const std::string &checkpoint_prefix) const;
  void load_checkpoint_state(const std::string &checkpoint_prefix);

  /**
   * Return true if the volume fields should be output at this time step.
   */
  bool should_output_volume_fields(const TimeHandler &time_handler) const
  {
    return output_param.write_results &&
           matches_frequency(time_handler, output_param.vtu_output_frequency);
  }

  /**
   * Return true if the skin fields should be output at this time step.
   */
  bool should_output_skin_fields(const TimeHandler &time_handler) const
  {
    return output_param.skin.write_results &&
           matches_frequency(time_handler, output_param.skin.output_frequency);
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
   * Write the postprocessing table with the given @p key, one of those in the
   * PostProcessingTables namespace, to the out stream, on rank 0 only. Nothing
   * is written if this table has no rows yet.
   */
  void write_table(const std::string &key, std::ostream &out = std::cout) const;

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
   * Return true if the current time step is a multiple of @p frequency, or if
   * it is the last time step.
   */
  static bool matches_frequency(const TimeHandler &time_handler,
                                const unsigned int frequency)
  {
    return time_handler.current_time_iteration % frequency == 0 ||
           time_handler.is_finished();
  }

  /**
   * Return true if the passed postprocessing should be output at this time
   * step.
   */
  bool should_output_postprocessing(
    const TimeHandler                                    &time_handler,
    const Parameters::PostProcessing::PostProcessingFile &postproc_file) const
  {
    return postproc_file.enable && postproc_file.write_results &&
           matches_frequency(time_handler, postproc_file.output_frequency);
  }

  /**
   * Return true if the passed dof-based postprocessing should be computed at
   * this time step.
   */
  bool should_compute_postprocessing(
    const TimeHandler                                    &time_handler,
    const Parameters::PostProcessing::PostProcessingBase &postprocessing) const
  {
    return postprocessing.enable &&
           matches_frequency(time_handler, postprocessing.output_frequency);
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
   * Add the .pvtu file @p pvtu_file written at this time step to the records
   * of a .pvd file, with its (pseudo-)time: @p prerefinement_records with the
   * prerefinement step as pseudo-time during a prerefinement step, and
   * @p records otherwise.
   */
  void add_pvd_record(
    const std::string                           &pvtu_file,
    const TimeHandler                           &time_handler,
    const PrefixData                            &prefix_data,
    std::vector<std::pair<double, std::string>> &records,
    std::vector<std::pair<double, std::string>> &prerefinement_records) const;

  /**
   * Add @p value to the current row of @p table, in scientific notation with
   * @p precision digits. A double is added to the column @p name, and the
   * components of a Tensor<1, dim> to the columns @p name + @p separator +
   * "x", "y" (and "z").
   */
  template <typename ValueType>
  void add_columns(TableHandler      &table,
                   const std::string &name,
                   const ValueType   &value,
                   const unsigned int precision,
                   const std::string &separator = "_");

  /**
   * Return the path of the postprocessing table file with the given @p prefix:
   * output directory + @p prefix + ".txt".
   */
  std::string table_file_name(const std::string &prefix) const
  {
    return output_param.output_dir + prefix + ".txt";
  }

  /**
   * Write the table with the given @p key to the file with the given
   * @p file_prefix, if the time step matches the output frequency of
   * @p postproc_param.
   */
  void write_table_if_needed(
    const std::string                                    &key,
    const std::string                                    &file_prefix,
    const Parameters::PostProcessing::PostProcessingFile &postproc_param,
    const TimeHandler                                    &time_handler) const;

  /**
   * Assign a slice index to the faces on the sliced boundary.
   */
  void create_slices();

  const ComponentOrdering &ordering;

  const Parameters::PostProcessing          &post_proc_param;
  const Parameters::Output                  &output_param;
  const Parameters::PhysicalProperties<dim> &physical_properties;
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

  // Slice index of the cells touching the sliced boundaries
  Vector<float> slice_indices;

  /**
   * Postprocessing tables (e.g., forces, forces per slice, structure position,
   * field integrals, multiphase indicators, etc.), keyed by the names in the
   * PostProcessingTables namespace. A table is created when its first row is
   * added.
   */
  std::map<std::string, TableHandler> tables;

  // Quasi-incompressible CHNS tables and the reference (first monitored)
  // state for the changes in mass, phase integral and energy.
  TableHandler chns_conservation_table;
  TableHandler chns_energy_table;
  TableHandler chns_phase_energy_table;
  bool         chns_reference_initialized       = false;
  double       chns_reference_time              = 0.;
  double       chns_initial_mass                = 0.;
  double       chns_initial_phase               = 0.;
  double       chns_initial_volume              = 0.;
  double       chns_initial_energy              = 0.;
  unsigned int chns_last_iteration              = numbers::invalid_unsigned_int;
  unsigned int chns_phase_energy_last_iteration = numbers::invalid_unsigned_int;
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
template <typename ValueType>
void PostProcessingHandler<dim>::add_columns(TableHandler      &table,
                                             const std::string &name,
                                             const ValueType   &value,
                                             const unsigned int precision,
                                             const std::string &separator)
{
  const auto add_column = [&](const std::string &key, const double v) {
    table.add_value(key, v);
    table.set_precision(key, precision);
    table.set_scientific(key, true);
  };

  if constexpr (std::is_same_v<ValueType, Tensor<1, dim>>)
  {
    const std::array<std::string, 3> axes = {{"x", "y", "z"}};
    for (unsigned int d = 0; d < dim; ++d)
      add_column(name + separator + axes[d], value[d]);
  }
  else
  {
    static_assert(std::is_same_v<ValueType, double>,
                  "The value must be a double or a Tensor<1, dim>");
    add_column(name, value);
  }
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
    subdomains = triangulation->locally_owned_subdomain();
  }

  // Compute slices indices once
  if (post_proc_param.slices.enable && slice_indices.size() == 0)
    create_slices();

  const bool output_volume = should_output_volume_fields(time_handler);
  const bool output_skin   = should_output_skin_fields(time_handler);

  // Export fields in volume
  if (output_volume)
    output_volume_fields(mapping, solution, time_handler, prefix_data);

  // Export fields on prescribed boundary (skin)
  if (output_skin)
    output_skin_fields(mapping, solution, time_handler, prefix_data);

  if (output_volume || output_skin)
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

  add_pvd_record(pvtu_file,
                 time_handler,
                 prefix_data,
                 visualization_times_and_names,
                 prerefinements_pseudotimes_and_names);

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

  add_pvd_record(pvtu_file,
                 time_handler,
                 prefix_data,
                 visualization_times_and_names_skin,
                 prerefinements_pseudotimes_and_names_skin);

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

  const std::string method =
    forces_param.method == Forces::ComputationMethod::stress_vector ?
      "stress_vector" :
      "lagrange_multiplier";

  // Local face forces, retained for each boundary to compute its slices.
  std::vector<Tensor<1, dim>> force_per_face(
    dof_handler.get_triangulation().n_faces());

  const auto compute_on_boundary = [&](const types::boundary_id boundary_id) {
    Tensor<1, dim> forces;
    switch (forces_param.method)
    {
      case Forces::ComputationMethod::stress_vector:
      {
        const FEValuesExtractors::Vector velocity_extractor(ordering.u_lower);
        const FEValuesExtractors::Scalar pressure_extractor(ordering.p_lower);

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

        const double pressure_scale = physical_properties.fluids[0].density;
        const double mu = physical_properties.fluids[0].dynamic_viscosity;

        forces =
          PostProcessingTools::compute_forces_on_boundary(dof_handler,
                                                          mapping,
                                                          face_quadrature,
                                                          solution,
                                                          boundary_id,
                                                          velocity_extractor,
                                                          pressure_extractor,
                                                          pressure_scale,
                                                          mu,
                                                          force_per_face);
        break;
      }
      case Forces::ComputationMethod::lagrange_multiplier:
      {
        AssertThrow(ordering.l_lower != numbers::invalid_unsigned_int,
                    ExcMessage(
                      "Cannot compute forces with a Lagrange multiplier "
                      "because the chosen solver does not have a Lagrange "
                      "multiplier variable."));

        const FEValuesExtractors::Vector lambda_extractor(ordering.l_lower);
        const double rho = physical_properties.fluids[0].density;
        forces           = PostProcessingTools::
          compute_forces_on_boundary_with_lagrange_multiplier(dof_handler,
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
    forces_per_boundary.emplace(id, compute_on_boundary(id));

  if (forces_param.verbosity == Parameters::Verbosity::verbose && mpi_rank == 0)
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

  // Add forces to forces table and write if time step matches frequency
  if (mpi_rank == 0)
  {
    auto &table = tables[PostProcessingTables::forces];
    for (const auto &[id, force] : forces_per_boundary)
    {
      table.add_value("time", time_handler.current_time);
      table.add_value("boundary", id);
      add_columns(table, "F", force, forces_param.precision, "");
    }
    write_table_if_needed(PostProcessingTables::forces,
                          forces_param.output_prefix,
                          forces_param,
                          time_handler);
  }

  // Compute forces on each slice of given boundary
  const auto &slices_param = post_proc_param.slices;
  if (slices_param.enable && slices_param.compute_forces_on_slices)
  {
    for (const auto id : slices_param.boundary_ids)
    {
      // Local force on each slice, stored as n_slices x dim components to sum
      // them over the ranks in a single reduction
      std::vector<double> local_components(slices_param.n_slices * dim, 0.);
      for (const auto &cell : dof_handler.active_cell_iterators())
        if (cell->is_locally_owned())
          for (const auto &face : cell->face_iterators())
            if (face->at_boundary() && face->boundary_id() == id)
            {
              AssertIndexRange(face->user_index(), slices_param.n_slices);
              for (unsigned int d = 0; d < dim; ++d)
                local_components[face->user_index() * dim + d] +=
                  force_per_face[face->index()][d];
            }

      std::vector<double> components(local_components.size());
      Utilities::MPI::sum(local_components,
                          dof_handler.get_mpi_communicator(),
                          components);

      std::vector<Tensor<1, dim>> forces_per_slice(slices_param.n_slices);
      for (unsigned int i = 0; i < slices_param.n_slices; ++i)
        for (unsigned int d = 0; d < dim; ++d)
          forces_per_slice[i][d] = components[i * dim + d];

      if (mpi_rank == 0)
      {
        auto &table = tables[PostProcessingTables::forces_per_slice];
        for (unsigned int i = 0; i < slices_param.n_slices; ++i)
        {
          table.add_value("time", time_handler.current_time);
          table.add_value("boundary", id);
          table.add_value("slice", i);
          add_columns(
            table, "F", forces_per_slice[i], forces_param.precision, "");
        }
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

      // Check that sum of forces on slices is the force on boundary, up to
      // round-off relative to the magnitude of that force
      {
        Tensor<1, dim> sum_slices;
        for (const auto &f : forces_per_slice)
          sum_slices += f;

        const Tensor<1, dim> &force_on_boundary = forces_per_boundary.at(id);
        AssertThrow((force_on_boundary - sum_slices).norm() <=
                      1e-10 * std::max(1., force_on_boundary.norm()),
                    ExcMessage(
                      "Sum of forces on slices does not match the total "
                      "forces on this boundary"));
      }
    }

    write_table_if_needed(PostProcessingTables::forces_per_slice,
                          forces_param.output_prefix + "_" +
                            slices_param.output_prefix,
                          slices_param,
                          time_handler);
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
    if (mpi_rank == 0)
    {
      auto &table = tables[PostProcessingTables::structure_position];
      table.add_value("time", time_handler.current_time);
      table.add_value("boundary", id);
      add_columns(table, "", mean_position, position_param.precision, "");
    }
  }
  write_table_if_needed(PostProcessingTables::structure_position,
                        position_param.output_prefix,
                        position_param,
                        time_handler);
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
    AssertThrow(ordering.has_variable(variable),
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

      const std::string key   = PostProcessingTables::field_integral(variable);
      auto             &table = tables[key];
      table.add_value("time", time_handler.current_time);
      add_columns(table, variable_name, integral, integral_param.precision);
      write_table_if_needed(key,
                            integral_param.output_prefix + "_" + variable_name,
                            integral_param,
                            time_handler);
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
  auto do_postprocessing = [&](const auto        &data,
                               const auto        &msg,
                               const std::string &key,
                               const auto        &param) {
    if (!param.enable)
      return;

    if (param.verbosity == Parameters::Verbosity::verbose)
    {
      std::cout << std::setprecision(param.precision);
      for (unsigned int i = 0; i < n_phases; ++i)
        std::cout << msg << " " << i << ":" << data[i] << std::endl;
    }

    auto &table = tables[key];
    table.add_value("time", time_handler.current_time);
    for (unsigned int i = 0; i < n_phases; ++i)
      add_columns(table, "phase" + std::to_string(i), data[i], param.precision);

    write_table_if_needed(key, param.output_prefix, param, time_handler);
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
                      PostProcessingTables::phase_volumes,
                      vol_param);

    do_postprocessing(phase_center_of_mass,
                      "Center of mass of phase ",
                      PostProcessingTables::phase_centers_of_mass,
                      cm_param);

    do_postprocessing(phase_average_velocity,
                      "Average velocity in phase ",
                      PostProcessingTables::phase_average_velocities,
                      vel_param);

    // Restore flags
    std::cout.precision(old_precision);
    std::cout.flags(old_flags);
  }
}

template <int dim>
template <class Archive>
void PostProcessingHandler<dim>::serialize(Archive &ar,
                                           const unsigned int /*version*/)
{
  ar &tables;
  ar &visualization_times_and_names;
  ar &visualization_times_and_names_skin;
}

template <int dim>
void PostProcessingHandler<dim>::clear_serialized_data()
{
  // The members serialized in serialize()
  tables.clear();
  visualization_times_and_names.clear();
  visualization_times_and_names_skin.clear();
}

#endif
