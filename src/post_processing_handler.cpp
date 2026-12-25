
#include <post_processing_handler.h>
#include <postprocessors_and_evaluators.h>

template <int dim>
PostProcessingHandler<dim>::PostProcessingHandler(
  const ComponentOrdering                                 &ordering,
  const ParameterReader<dim>                              &param,
  const Triangulation<dim>                                &triangulation,
  const DoFHandler<dim>                                   &dof_handler,
  const std::vector<std::pair<std::string, unsigned int>> &fields_description)
  : ordering(ordering)
  , post_proc_param(param.postprocessing)
  , output_param(param.output)
  , physical_properties(param.physical_properties)
  , fe_param(param.finite_elements)
  , triangulation(&triangulation, typeid(*this).name())
  , dof_handler(&dof_handler, typeid(*this).name())
  , mpi_communicator(dof_handler.get_mpi_communicator())
  , mpi_rank(Utilities::MPI::this_mpi_process(mpi_communicator))
{
  if (output_param.write_results || output_param.skin.write_results)
  {
    for (const auto &[name, n_comp] : fields_description)
      for (unsigned int d = 0; d < n_comp; ++d)
      {
        solution_names.push_back(name);
        data_component_interpretation.push_back(
          n_comp == 1 ?
            DataComponentInterpretation::component_is_scalar :
            DataComponentInterpretation::component_is_part_of_vector);
      }
  }

  this->attach_triangulation_and_dof_handler(triangulation, dof_handler);

  // Create the required DataPostProcessors
  {
    const auto &pp = param.postprocessing;
    using PP       = Parameters::PostProcessing;

    if (pp.vorticity.enable and
        pp.vorticity.method == PP::Vorticity::ComputationMethod::discontinuous)
      postprocessors.emplace_back(
        std::make_unique<PostProcessingTools::VorticityPostProcessor<dim>>(
          ordering));
    if (pp.q_criterion.enable and
        pp.q_criterion.method ==
          PP::QCriterion::ComputationMethod::discontinuous)
      postprocessors.emplace_back(
        std::make_unique<PostProcessingTools::QCriterionPostProcessor<dim>>(
          ordering));
  }
}

template <int dim>
void PostProcessingHandler<dim>::attach_triangulation_and_dof_handler(
  const Triangulation<dim> &triangulation,
  const DoFHandler<dim>    &dof_handler)
{
  Assert(&dof_handler.get_triangulation() == &triangulation,
         ExcMessage("The provided triangulation does not match the one "
                    "attached to the provided DoFHandler"));

  // Assign triangulation and dof handler to this object
  this->triangulation = &triangulation;
  this->dof_handler   = &dof_handler;

  // Create new DataOuts
  if (output_param.write_results)
  {
    data_out = std::make_unique<DataOut<dim>>();
    data_out->attach_dof_handler(dof_handler);

    // Write high-order elements if needed
    if (fe_param.mapping_degree > 1)
    {
      DataOutBase::VtkFlags flags;
      flags.write_higher_order_cells = true;
      data_out->set_flags(flags);
    }
  }

  if (output_param.skin.write_results)
  {
    // build_patches is not (yet) implemented for DataOutFaces in hp context,
    // but at this point the dof_handler might not yet be initialized.
    // The check is done in output_skin_fields instead.
    data_out_skin =
      std::make_unique<PostProcessingTools::DataOutFacesOnBoundary<dim>>(
        triangulation, output_param.skin.boundary_id);
    data_out_skin->attach_dof_handler(dof_handler);

    // Write high-order elements if needed
    if (fe_param.mapping_degree > 1)
    {
      DataOutBase::VtkFlags flags;
      flags.write_higher_order_cells = true;
      data_out_skin->set_flags(flags);
    }
  }

  // Clear the stored cell-based vectors
  subdomains.reinit(0);
  slice_indices.reinit(0);
}

template <int dim>
void PostProcessingHandler<dim>::add_pvd_record(
  const std::string                           &pvtu_file,
  const TimeHandler                           &time_handler,
  const PrefixData                            &prefix_data,
  std::vector<std::pair<double, std::string>> &records,
  std::vector<std::pair<double, std::string>> &prerefinement_records) const
{
  if (prefix_data.is_prerefinement_step)
  {
    prerefinement_records.emplace_back(
      static_cast<double>(prefix_data.prerefinement_step), pvtu_file);
    return;
  }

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
  records.emplace_back(time_handler.is_steady() ?
                         static_cast<double>(
                           time_handler.current_time_iteration) :
                         current_time,
                       pvtu_file);
}

template <int dim>
void PostProcessingHandler<dim>::write_pvd(const PrefixData &prefix_data) const
{
  if (mpi_rank != 0)
    return;

  std::string suffix = "";
  prefix_data.append_to_prefix_or_suffix(output_param, true, suffix);
  suffix += ".pvd";

  const auto write_record =
    [&](const std::string                                 &prefix,
        const std::vector<std::pair<double, std::string>> &records) {
      const std::string file_name = output_param.output_dir + prefix + suffix;
      std::ofstream     pvd_output(file_name);
      AssertThrow(pvd_output, ExcFileNotOpen(file_name));
      DataOutBase::write_pvd_record(pvd_output, records);
    };

  // Same prefix as the skin vtu files
  const std::string skin_prefix =
    output_param.output_prefix + "_" + output_param.skin.output_prefix;

  if (prefix_data.is_prerefinement_step)
  {
    if (!prerefinements_pseudotimes_and_names.empty())
      write_record(output_param.output_prefix,
                   prerefinements_pseudotimes_and_names);
    if (!prerefinements_pseudotimes_and_names_skin.empty())
      write_record(skin_prefix, prerefinements_pseudotimes_and_names_skin);
  }
  else
  {
    if (output_param.write_results)
      write_record(output_param.output_prefix, visualization_times_and_names);
    if (output_param.skin.write_results)
      write_record(skin_prefix, visualization_times_and_names_skin);
  }
}

template <int dim>
void PostProcessingHandler<dim>::create_slices()
{
  const std::string &dir = post_proc_param.slices.along_which_axis;

  AssertThrow(dir == "x" || dir == "y" || (dim == 3 && dir == "z"),
              ExcMessage(dim == 2 ?
                           "slicing_direction must be 'x' or 'y' in 2D." :
                           "slicing_direction must be 'x', 'y' or 'z' in 3D."));

  using SliceAxis      = PostProcessingTools::SliceAxis;
  const SliceAxis axis = (dir == "x" ? SliceAxis::x :
                          dir == "y" ? SliceAxis::y :
                                       SliceAxis::z);

  for (const auto id : post_proc_param.slices.boundary_ids)
    PostProcessingTools::set_slice_index_on_boundary<dim>(
      *triangulation, id, post_proc_param.slices.n_slices, axis);

  // Store slice indices as cell-based data.
  // If a face is on the sliced boundary, set its cell slice index to the
  // face user index.
  slice_indices.reinit(triangulation->n_active_cells());
  for (const auto &cell : triangulation->active_cell_iterators())
    if (cell->is_locally_owned())
      for (const auto &face : cell->face_iterators())
        if (face->at_boundary() &&
            std::binary_search(post_proc_param.slices.boundary_ids.begin(),
                               post_proc_param.slices.boundary_ids.end(),
                               face->boundary_id()))
        {
          slice_indices[cell->active_cell_index()] = face->user_index();
          break;
        }
}

template <int dim>
void PostProcessingHandler<dim>::clear()
{
  if (data_out)
    data_out->clear_data_vectors();
  if (data_out_skin)
    data_out_skin->clear_data_vectors();
  visualization_times_and_names.clear();
  visualization_times_and_names_skin.clear();
  subdomains.reinit(0);
  slice_indices.reinit(0);
}

template <int dim>
void PostProcessingHandler<dim>::add_rigid_body_motion(
  const Tensor<1, dim> &displacement,
  const Tensor<1, dim> &velocity,
  const Tensor<1, dim> &acceleration,
  const Tensor<1, dim> &force_modified_pressure,
  const Tensor<1, dim> &force,
  const TimeHandler    &time_handler)
{
  if (mpi_rank != 0)
    return;

  const auto &motion_param = post_proc_param.rigid_body_motion;

  const std::vector<std::pair<std::string, const Tensor<1, dim> &>> values = {
    {"X", displacement},
    {"V", velocity},
    {"A", acceleration},
    {"F_tilde", force_modified_pressure},
    {"F", force}};

  if (motion_param.verbosity == Parameters::Verbosity::verbose)
  {
    std::ios::fmtflags old_flags     = std::cout.flags();
    unsigned int       old_precision = std::cout.precision();

    std::cout << std::scientific << std::setprecision(motion_param.precision)
              << std::showpos << std::endl
              << "Rigid body motion:" << std::endl;
    for (const auto &[name, value] : values)
    {
      std::cout << name << " =";
      for (unsigned int d = 0; d < dim; ++d)
        std::cout << " " << value[d];
      std::cout << std::endl;
    }

    std::cout.precision(old_precision);
    std::cout.flags(old_flags);
  }

  auto &table = tables[PostProcessingTables::rigid_body_motion];
  table.add_value("time", time_handler.current_time);
  for (const auto &[name, value] : values)
    add_columns(table, name, value, motion_param.precision);
  write_table_if_needed(PostProcessingTables::rigid_body_motion,
                        motion_param.output_prefix,
                        motion_param,
                        time_handler);
}

template <int dim>
void PostProcessingHandler<dim>::write_table_if_needed(
  const std::string                                    &key,
  const std::string                                    &file_prefix,
  const Parameters::PostProcessing::PostProcessingFile &postproc_param,
  const TimeHandler                                    &time_handler) const
{
  if (mpi_rank == 0 &&
      should_output_postprocessing(time_handler, postproc_param))
  {
    const std::string file_name = output_param.text_file_name(file_prefix);
    std::ofstream     outfile(file_name);
    AssertThrow(outfile, ExcFileNotOpen(file_name));
    write_table(key, outfile);
  }
}

template <int dim>
void PostProcessingHandler<dim>::write_table(const std::string &key,
                                             std::ostream      &out) const
{
  if (mpi_rank != 0)
    return;

  // TableHandler formats each entry with the precision and notation of its
  // column, so the flags of the stream do not apply.
  const auto it = tables.find(key);
  if (it != tables.end())
    it->second.write_text(out);
}

template <int dim>
std::unique_ptr<PostProcessingTools::PostprocessorAtDofBase<dim>>
PostProcessingHandler<dim>::create_field_postprocessor(
  const PostProcessingTools::PostprocessorAtDofTypes type,
  const ParameterReader<dim>                        &param,
  const Mapping<dim>                                &mapping,
  const Quadrature<dim>                             &cell_quadrature,
  const bool                                         with_moving_mesh)
{
  using namespace PostProcessingTools;
  using Vorticity  = Parameters::PostProcessing::Vorticity;
  using QCriterion = Parameters::PostProcessing::QCriterion;

  switch (type)
  {
    case PostprocessorAtDofTypes::vorticity:
      switch (param.postprocessing.vorticity.method)
      {
        case Vorticity::ComputationMethod::discontinuous:
          // Nothing to do: the DataPostprocessor was created in the
          // constructor.
          return nullptr;
        case Vorticity::ComputationMethod::l2_projection:
          return std::make_unique<
            FieldPostprocessorGenerator<dim, VorticityEvaluator, L2Projection>>(
            param,
            ordering,
            mapping,
            *dof_handler,
            cell_quadrature,
            with_moving_mesh);
        case Vorticity::ComputationMethod::weighted_average:
          return std::make_unique<
            FieldPostprocessorGenerator<dim,
                                        VorticityEvaluator,
                                        WeightedAverage>>(param,
                                                          ordering,
                                                          mapping,
                                                          *dof_handler,
                                                          cell_quadrature,
                                                          with_moving_mesh);
        default:
          DEAL_II_NOT_IMPLEMENTED();
      }
    case PostprocessorAtDofTypes::q_criterion:
      switch (param.postprocessing.q_criterion.method)
      {
        case QCriterion::ComputationMethod::discontinuous:
          // Nothing to do: the DataPostprocessor was created in the
          // constructor.
          return nullptr;
        case QCriterion::ComputationMethod::l2_projection:
          return std::make_unique<
            FieldPostprocessorGenerator<dim,
                                        QCriterionEvaluator,
                                        L2Projection>>(param,
                                                       ordering,
                                                       mapping,
                                                       *dof_handler,
                                                       cell_quadrature,
                                                       with_moving_mesh);
        case QCriterion::ComputationMethod::weighted_average:
          return std::make_unique<
            FieldPostprocessorGenerator<dim,
                                        QCriterionEvaluator,
                                        WeightedAverage>>(param,
                                                          ordering,
                                                          mapping,
                                                          *dof_handler,
                                                          cell_quadrature,
                                                          with_moving_mesh);
        default:
          DEAL_II_NOT_IMPLEMENTED();
      }
    case PostprocessorAtDofTypes::mesh_velocity:
      return std::make_unique<MeshVelocityPostprocessor<dim>>(
        ordering, param, mapping, *dof_handler, cell_quadrature);
    default:
      DEAL_II_NOT_IMPLEMENTED();
  }
  DEAL_II_ASSERT_UNREACHABLE();
  return nullptr;
}

template <int dim>
void PostProcessingHandler<dim>::create_field_postprocessors(
  const ParameterReader<dim> &param,
  const Mapping<dim>         &mapping,
  const Quadrature<dim>      &cell_quadrature,
  const bool                  with_moving_mesh)
{
  for (const auto &[type, postprocessor_param_ptr] :
       param.postprocessing.field_postprocessors)
    if (postprocessor_param_ptr->enable)
      field_postprocessors[type] = create_field_postprocessor(
        type, param, mapping, cell_quadrature, with_moving_mesh);
}

template class PostProcessingHandler<2>;
template class PostProcessingHandler<3>;
