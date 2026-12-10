
#include <boost/archive/binary_iarchive.hpp>
#include <boost/archive/binary_oarchive.hpp>
#include <cahn_hilliard.h>
#include <post_processing_handler.h>
#include <postprocessors_and_evaluators.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>

namespace
{
  template <int dim>
  class DensityPostprocessor : public DataPostprocessorScalar<dim>
  {
  public:
    DensityPostprocessor(unsigned int phase_component, double rho0, double rho1)
      : DataPostprocessorScalar<dim>("density", update_values)
      , phase_component(phase_component)
      , rho0(rho0)
      , rho1(rho1)
    {}
    void
    evaluate_vector_field(const DataPostprocessorInputs::Vector<dim> &input,
                          std::vector<Vector<double>> &output) const override
    {
      for (unsigned int q = 0; q < output.size(); ++q)
        output[q][0] =
          CahnHilliard::linear_mixing(input.solution_values[q][phase_component],
                                      rho0,
                                      rho1);
    }

  private:
    const unsigned int phase_component;
    const double       rho0, rho1;
  };

  template <int dim>
  class KortewegForcePostprocessor : public DataPostprocessorVector<dim>
  {
  public:
    explicit KortewegForcePostprocessor(const ComponentOrdering &ordering)
      : DataPostprocessorVector<dim>("surface_tension_force",
                                     update_values | update_gradients)
      , phase_component(ordering.phi_lower)
      , potential_component(ordering.mu_lower)
    {}
    void
    evaluate_vector_field(const DataPostprocessorInputs::Vector<dim> &input,
                          std::vector<Vector<double>> &output) const override
    {
      // Body force in the physical-pressure formulation, p = p_B + phi*mu.
      for (unsigned int q = 0; q < output.size(); ++q)
        for (unsigned int d = 0; d < dim; ++d)
          output[q][d] = input.solution_values[q][potential_component] *
                         input.solution_gradients[q][phase_component][d];
    }

  private:
    const unsigned int phase_component, potential_component;
  };
} // namespace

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
    // VTU output can precede the first diagnostic or checkpoint.
    if (!output_param.output_dir.empty())
      std::filesystem::create_directories(output_param.output_dir);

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
    if (CahnHilliard::uses_laplace_beltrami(param.cahn_hilliard))
      postprocessors.emplace_back(
        std::make_unique<
          PostProcessingTools::PhysicalPressurePostProcessor<dim>>(ordering));
    // The quasi-incompressible CHNS model also outputs its mobility, which
    // depends on the phase for the degenerate law or density compensation.
    if (CahnHilliard::is_quasi_incompressible_model(param.cahn_hilliard))
    {
      postprocessors.emplace_back(std::make_unique<DensityPostprocessor<dim>>(
        ordering.phi_lower,
        physical_properties.fluids[0].density,
        physical_properties.fluids[1].density));
      if (!CahnHilliard::uses_laplace_beltrami(param.cahn_hilliard))
        postprocessors.emplace_back(
          std::make_unique<KortewegForcePostprocessor<dim>>(ordering));
      postprocessors.emplace_back(
        std::make_unique<PostProcessingTools::MobilityPostProcessor<dim>>(
          ordering,
          param.cahn_hilliard,
          physical_properties.fluids[0].density,
          physical_properties.fluids[1].density));
    }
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

  if (prefix_data.is_prerefinement_step)
  {
    if (!prerefinements_pseudotimes_and_names.empty())
      write_record(output_param.output_prefix,
                   prerefinements_pseudotimes_and_names);
    if (!prerefinements_pseudotimes_and_names_skin.empty())
      write_record(output_param.skin.output_prefix,
                   prerefinements_pseudotimes_and_names_skin);
  }
  else
  {
    if (output_param.write_results)
      write_record(output_param.output_prefix, visualization_times_and_names);
    if (output_param.skin.write_results)
      write_record(output_param.skin.output_prefix,
                   visualization_times_and_names_skin);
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
void PostProcessingHandler<dim>::write_table_if_needed(
  const std::string                                    &key,
  const std::string                                    &file_prefix,
  const Parameters::PostProcessing::PostProcessingFile &postproc_param,
  const TimeHandler                                    &time_handler) const
{
  if (mpi_rank == 0 &&
      should_output_postprocessing(time_handler, postproc_param))
  {
    const std::string file_name = table_file_name(file_prefix);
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

template <int dim>
void PostProcessingHandler<dim>::process_chns_integrals(
  const PostProcessingTools::CHNSIntegralData &data,
  const TimeHandler                           &time_handler)
{
  using I       = PostProcessingTools::CHNSIntegralData;
  const auto &v = data.sums;
  if (!chns_reference_initialized)
  {
    chns_reference_initialized = true;
    chns_reference_time        = time_handler.current_time;
    chns_initial_mass          = v[I::AffineMass];
    chns_initial_phase         = v[I::PhaseIntegral];
    chns_initial_volume        = v[I::Volume];
    chns_initial_energy        = data.total_energy();
  }
  const bool process_domain =
    chns_last_iteration != time_handler.current_time_iteration;
  const bool process_phases = needs_chns_phase_energy(time_handler);
  if (!process_domain && !process_phases)
    return;
  if (process_domain)
    chns_last_iteration = time_handler.current_time_iteration;
  if (process_phases)
    chns_phase_energy_last_iteration = time_handler.current_time_iteration;

  const double nan = std::numeric_limits<double>::quiet_NaN();

  // Only rank 0 writes; propagate its errors so that every rank throws.
  std::string error;
  if (mpi_rank == 0)
  {
    try
    {
      const auto add = [](TableHandler      &table,
                          const std::string &key,
                          const double       value,
                          const unsigned int precision) {
        table.add_value(key, value);
        table.set_precision(key, precision);
        table.set_scientific(key, true);
      };
      const auto add_time = [&](TableHandler &table, const auto &param) {
        add(table, "time", time_handler.current_time, param.precision);
        table.add_value("iteration", time_handler.current_time_iteration);
      };
      // Print "<label> at t=<time>: <details>" if verbose, and write the table.
      const auto output = [&](const TableHandler &table,
                              const auto         &param,
                              const std::string  &label,
                              const auto         &write_details) {
        if (param.verbosity == Parameters::Verbosity::verbose)
        {
          std::ostringstream line;
          line << std::scientific << std::setprecision(param.precision) << label
               << " at t=" << time_handler.current_time << ": ";
          write_details(line);
          std::cout << line.str() << '\n';
        }
        if (should_output_postprocessing(time_handler, param))
        {
          std::filesystem::create_directories(output_param.output_dir);
          const std::string filename =
            output_param.output_dir + param.output_prefix + ".txt";
          std::ofstream stream(filename);
          AssertThrow(stream.good(), ExcMessage("Cannot write " + filename));
          table.write_text(stream);
        }
      };

      const auto &conservation = post_proc_param.chns_conservation;
      if (conservation.enable && process_domain)
      {
        auto &table = chns_conservation_table;
        add_time(table, conservation);
        add(table,
            "reference_time",
            chns_reference_time,
            conservation.precision);
        const auto entry = [&](const std::string &key, const double value) {
          add(table, key, value, conservation.precision);
        };
        entry("domain_volume", v[I::Volume]);
        entry("mass_affine", v[I::AffineMass]);
        entry("phase_integral", v[I::PhaseIntegral]);
        entry("mass_positive", v[I::PositiveMass]);
        entry("mass_change_from_reference",
              v[I::AffineMass] - chns_initial_mass);
        entry("mass_relative_change",
              chns_initial_mass != 0. ?
                (v[I::AffineMass] - chns_initial_mass) / chns_initial_mass :
                nan);
        entry("phase_change_from_reference",
              v[I::PhaseIntegral] - chns_initial_phase);
        entry("phase_volume_relative_change",
              chns_initial_volume > 0. ?
                (v[I::PhaseIntegral] - chns_initial_phase) /
                  chns_initial_volume :
                nan);
        entry("mass_step_change", v[I::AffineMass] - v[I::OldAffineMass]);
        entry("phase_step_change",
              v[I::PhaseIntegral] - v[I::OldPhaseIntegral]);
        output(table, conservation, "CHNS conservation", [&](auto &line) {
          line << "mass=" << v[I::AffineMass]
               << ", phase=" << v[I::PhaseIntegral];
        });
      }

      const auto &energy = post_proc_param.chns_energy;
      if (energy.enable && process_domain)
      {
        auto &table = chns_energy_table;
        add_time(table, energy);
        add(table, "reference_time", chns_reference_time, energy.precision);
        const auto entry = [&](const std::string &key, const double value) {
          add(table, key, value, energy.precision);
        };
        entry("kinetic_energy", v[I::KineticEnergy]);
        entry("bulk_energy", v[I::BulkEnergy]);
        if (data.nodal_penalty_enabled)
        {
          entry("phase_penalty_energy", v[I::PenaltyEnergy]);
          entry("phase_penalty_temporal_power", v[I::PenaltyTemporalPower]);
        }
        entry("gradient_energy", v[I::GradientEnergy]);
        entry("interfacial_energy", v[I::InterfacialEnergy]);
        entry("gravitational_energy", v[I::GravitationalEnergy]);
        entry("total_energy", data.total_energy());
        entry("energy_change_from_reference",
              data.total_energy() - chns_initial_energy);
        entry("viscous_dissipation", v[I::ViscousDissipation]);
        entry("diffusive_dissipation", v[I::DiffusiveDissipation]);

        const auto &coefficients = time_handler.get_bdf_coefficients();
        const bool  snapshot     = time_handler.current_time_iteration == 0 ||
                              time_handler.current_time_iteration ==
                                time_handler.time_iteration_at_last_restart;
        const bool bdf2 =
          !snapshot && coefficients.size() == 3 && coefficients[2] != 0.;
        const double dt = snapshot ? 0. : time_handler.get_current_timestep();
        const bool   constant_bdf2 =
          bdf2 && std::abs(dt * coefficients[0] - 1.5) < 1.e-12 &&
          std::abs(dt * coefficients[1] + 2.) < 1.e-12 &&
          std::abs(dt * coefficients[2] - 0.5) < 1.e-12;
        const double dissipation =
          v[I::ViscousDissipation] + v[I::DiffusiveDissipation];
        // E^{n+1} - E^n + dt (viscous + diffusive dissipation). With BDF1,
        // adding the numerical dissipation closes the energy identity.
        const double defect =
          data.total_energy() - v[I::OldEnergy] + dt * dissipation;
        const double capillary_power = v[I::CapillaryPower];
        if (data.laplace_beltrami)
          entry("capillary_power", capillary_power);
        if (data.profile_correction)
        {
          entry("profile_correction_work", v[I::ProfileCorrectionWork]);
          entry("profile_correction_flux_l2",
                std::sqrt(v[I::ProfileCorrectionFluxNormSquared]));
        }
        // Powers outside the proved estimate: CSS and profile correction.
        const double extra_power =
          capillary_power + v[I::ProfileCorrectionWork];
        const double balance =
          bdf2 ? nan : defect + v[I::NumericalEnergyLoss] + dt * extra_power;
        entry("effective_bdf_order", snapshot ? 0. : (bdf2 ? 2. : 1.));
        entry("physical_energy_increment_plus_dissipation", defect);
        entry("energy_balance_residual", balance);
        entry("temporal_energy_balance_residual",
              v[I::KineticTemporalPower] + v[I::BulkTemporalPower] +
                v[I::GradientTemporalPower] + v[I::GravitationalTemporalPower] +
                (snapshot ? 0. : dissipation + extra_power));
        entry("bdf2_modified_kinetic_energy",
              bdf2 ? v[I::ModifiedKineticEnergy] : nan);
        entry("bdf2_modified_gradient_energy",
              bdf2 ? v[I::ModifiedGradientEnergy] : nan);
        entry("bdf2_constant_step", constant_bdf2 ? 1. : 0.);
        entry("bdf2_kinetic_remainder",
              constant_bdf2 ? v[I::BDF2KineticRemainder] : nan);
        entry("bdf2_gradient_remainder",
              constant_bdf2 ? v[I::BDF2GradientRemainder] : nan);
        entry("bdf2_kinetic_identity_residual",
              constant_bdf2 ? v[I::BDF2KineticIdentityResidual] : nan);
        entry("bdf2_gradient_identity_residual",
              constant_bdf2 ? v[I::BDF2GradientIdentityResidual] : nan);
        output(table, energy, "CHNS energy", [&](auto &line) {
          line << "total energy=" << data.total_energy();
          if (data.laplace_beltrami)
            line << ", capillary power=" << capillary_power;
          if (data.profile_correction)
            line << ", profile correction work=" << v[I::ProfileCorrectionWork];
          if (data.laplace_beltrami || data.profile_correction)
            line << ", BDF1 balance=" << balance;
        });
      }

      if (process_phases)
      {
        using E                  = PostProcessingTools::CHNSEnergyComponents;
        const auto &phase_energy = post_proc_param.chns_phase_energy;
        auto       &table        = chns_phase_energy_table;
        add_time(table, phase_energy);
        for (unsigned int phase = 0; phase < data.phase_energy.size(); ++phase)
        {
          const auto       &e      = data.phase_energy[phase];
          const std::string suffix = "_phase_" + std::to_string(phase);
          const auto entry = [&](const std::string &key, const double value) {
            add(table, key + suffix, value, phase_energy.precision);
          };
          entry("kinetic_energy", e.values[E::Kinetic]);
          entry("bulk_energy", e.values[E::Bulk]);
          entry("gradient_energy", e.values[E::Gradient]);
          entry("interfacial_energy", e.interfacial_energy());
          entry("gravitational_energy", e.values[E::Gravitational]);
          entry("total_energy", e.total_energy());
        }
        output(table, phase_energy, "CHNS phase energy", [&](auto &line) {
          line << "total energy=" << data.total_energy();
          for (unsigned int phase = 0; phase < data.phase_energy.size();
               ++phase)
            line << ", phase " << phase << '='
                 << data.phase_energy[phase].total_energy();
        });
      }
    }
    catch (const std::exception &exception)
    {
      error = exception.what();
    }
  }
  error = Utilities::MPI::broadcast(mpi_communicator, error, 0);
  AssertThrow(error.empty(), ExcMessage(error));
}

template <int dim>
void PostProcessingHandler<dim>::save_checkpoint_state(
  const std::string &checkpoint_prefix) const
{
  std::string error;
  if (mpi_rank == 0)
    try
    {
      const std::string filename = checkpoint_prefix + ".postprocessing";
      std::ofstream     stream(filename, std::ios::binary);
      AssertThrow(stream.good(), ExcMessage("Cannot write " + filename));
      stream << "FEZ_POSTPROCESSING_V1\n";
      // Binary archives preserve the NaN entries of the BDF diagnostics.
      boost::archive::binary_oarchive archive(stream);
      archive << chns_reference_initialized << chns_reference_time
              << chns_initial_mass << chns_initial_phase << chns_initial_volume
              << chns_initial_energy << chns_last_iteration
              << chns_conservation_table << chns_energy_table
              << chns_phase_energy_last_iteration << chns_phase_energy_table;
    }
    catch (const std::exception &exception)
    {
      error = exception.what();
    }
  error = Utilities::MPI::broadcast(mpi_communicator, error, 0);
  AssertThrow(error.empty(), ExcMessage(error));
}

template <int dim>
void PostProcessingHandler<dim>::load_checkpoint_state(
  const std::string &checkpoint_prefix)
{
  std::string error;
  if (mpi_rank == 0)
    try
    {
      const std::string filename = checkpoint_prefix + ".postprocessing";
      std::ifstream     stream(filename, std::ios::binary);
      // Checkpoints written without a sidecar start a new reference here.
      if (stream)
      {
        std::string version;
        std::getline(stream, version);
        AssertThrow(version == "FEZ_POSTPROCESSING_V1",
                    ExcMessage(
                      "Unsupported postprocessing checkpoint format in " +
                      filename));
        boost::archive::binary_iarchive archive(stream);
        archive >> chns_reference_initialized >> chns_reference_time >>
          chns_initial_mass >> chns_initial_phase >> chns_initial_volume >>
          chns_initial_energy >> chns_last_iteration >>
          chns_conservation_table >> chns_energy_table >>
          chns_phase_energy_last_iteration >> chns_phase_energy_table;
      }
    }
    catch (const std::exception &exception)
    {
      error = exception.what();
    }
  error = Utilities::MPI::broadcast(mpi_communicator, error, 0);
  AssertThrow(error.empty(), ExcMessage(error));
  chns_reference_initialized =
    Utilities::MPI::broadcast(mpi_communicator, chns_reference_initialized, 0);
  chns_last_iteration =
    Utilities::MPI::broadcast(mpi_communicator, chns_last_iteration, 0);
  chns_phase_energy_last_iteration =
    Utilities::MPI::broadcast(mpi_communicator,
                              chns_phase_energy_last_iteration,
                              0);
  std::vector<double> reference = {chns_reference_time,
                                   chns_initial_mass,
                                   chns_initial_phase,
                                   chns_initial_volume,
                                   chns_initial_energy};
  reference = Utilities::MPI::broadcast(mpi_communicator, reference, 0);
  chns_reference_time = reference[0];
  chns_initial_mass   = reference[1];
  chns_initial_phase  = reference[2];
  chns_initial_volume = reference[3];
  chns_initial_energy = reference[4];
}

template class PostProcessingHandler<2>;
template class PostProcessingHandler<3>;
