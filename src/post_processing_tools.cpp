
#include <assembly/quasi_incompressible_chns_assembler.h>
#include <chns_profile_correction.h>
#include <chns_profile_correction_strain.h>
#include <deal.II/base/exceptions.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/tria.h>
#include <post_processing_handler.h>
#include <post_processing_tools.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace PostProcessingTools
{
  namespace
  {
    void add_phase_energy(CHNSIntegralData           &data,
                          const double                phase,
                          const double                weight,
                          const CHNSEnergyComponents &energy)
    {
      auto &values = data.phase_energy[phase < 0. ? 1 : 0].values;
      for (unsigned int k = 0; k < values.size(); ++k)
        values[k] += weight * energy.values[k];
    }

    /**
     * Sum the domain and phase integrals over all processes, in one
     * collective operation.
     */
    void sum_chns_integrals(CHNSIntegralData &data, const MPI_Comm communicator)
    {
      std::array<double,
                 CHNSIntegralData::IntegralCount +
                   2 * CHNSEnergyComponents::ComponentCount>
                   integrals{};
      unsigned int index = 0;
      for (const double value : data.sums)
        integrals[index++] = value;
      for (const auto &phase : data.phase_energy)
        for (const double value : phase.values)
          integrals[index++] = value;
      Utilities::MPI::sum<double>(
        ArrayView<const double>(integrals.data(), integrals.size()),
        communicator,
        ArrayView<double>(integrals.data(), integrals.size()));
      index = 0;
      for (auto &value : data.sums)
        value = integrals[index++];
      for (auto &phase : data.phase_energy)
        for (auto &value : phase.values)
          value = integrals[index++];
    }
  } // namespace

  template <int dim>
  DataOutFacesOnBoundary<dim>::DataOutFacesOnBoundary(
    const Triangulation<dim> &triangulation,
    const types::boundary_id  boundary_id)
    : DataOutFaces<dim>(/*surface_only =*/true)
    , triangulation(triangulation)
    , boundary_id(boundary_id)
  {}

  template <int dim>
  typename DataOutFacesOnBoundary<dim>::FaceDescriptor
  DataOutFacesOnBoundary<dim>::first_face()
  {
    // Find first active cell with a face on the prescribed boundary
    for (const auto &cell : this->triangulation.active_cell_iterators())
      if (cell->is_locally_owned())
        for (const unsigned int f : cell->face_indices())
        {
          const auto &face = cell->face(f);
          if (face->at_boundary() && face->boundary_id() == this->boundary_id)
            return FaceDescriptor(cell, f);
        }

    // just return an invalid descriptor if we haven't found a locally
    // owned face. this can happen in parallel where all boundary
    // faces are owned by other processors
    return FaceDescriptor();
  }

  template <int dim>
  typename DataOutFacesOnBoundary<dim>::FaceDescriptor
  DataOutFacesOnBoundary<dim>::next_face(const FaceDescriptor &old_face)
  {
    FaceDescriptor face = old_face;

    // first check whether the present cell has more faces on the boundary.
    // since we started with this face, its cell must clearly be locally owned
    Assert(face.first->is_locally_owned(), ExcInternalError());
    for (unsigned int f = face.second + 1; f < face.first->n_faces(); ++f)
    {
      const auto &face_iter = face.first->face(f);
      if (face_iter->at_boundary() &&
          face_iter->boundary_id() == this->boundary_id)
      {
        // Return this face
        face.second = f;
        return face;
      }
    }

    // otherwise find the next active cell that has a face on the boundary
    typename Triangulation<dim>::active_cell_iterator active_cell = face.first;
    ++active_cell;

    while (active_cell != this->triangulation.end())
    {
      if (active_cell->is_locally_owned())
        for (const unsigned int f : face.first->face_indices())
          if (active_cell->face(f)->at_boundary() &&
              active_cell->face(f)->boundary_id() == this->boundary_id)
          {
            face.first  = active_cell;
            face.second = f;
            return face;
          }
      ++active_cell;
    }

    // If no face was found, return with invalid pointer
    face.first  = this->triangulation.end();
    face.second = 0;
    return face;
  }

  template class DataOutFacesOnBoundary<2>;
  template class DataOutFacesOnBoundary<3>;

  template <int dim, typename VectorType>
  CHNSIntegralData compute_chns_integrals(
    const Parameters::CahnHilliard<dim>       &ch,
    const Parameters::PhysicalProperties<dim> &physical_properties,
    const ComponentOrdering                   &ordering,
    const DoFHandler<dim>                     &dof_handler,
    const Mapping<dim>                        &mapping,
    const Quadrature<dim>                     &quadrature,
    const Quadrature<dim - 1>                 &face_quadrature,
    const VectorType                          &solution,
    const std::vector<VectorType>             &previous_solutions,
    const TimeHandler                         &time_handler,
    const CahnHilliard::ProfileCorrectionStrainScaling<dim> *strain_scaling)
  {
    namespace ES = Assembly::IncompressibleCHNS::EnergyStable;

    const FEValuesExtractors::Vector velocity_extractor(ordering.u_lower);
    const FEValuesExtractors::Scalar pressure_extractor(ordering.p_lower);
    const FEValuesExtractors::Scalar tracer_extractor(ordering.phi_lower);
    const FEValuesExtractors::Scalar potential_extractor(ordering.mu_lower);

    const auto  &pp   = physical_properties;
    const double rho0 = pp.fluids[0].density, rho1 = pp.fluids[1].density;
    const double eta0  = rho0 * pp.fluids[0].kinematic_viscosity;
    const double eta1  = rho1 * pp.fluids[1].kinematic_viscosity;
    const double sigma = CahnHilliard::sigma_tilde_from_surface_tension(ch);
    const double gamma = sigma * ch.epsilon_interface;
    const double beta_inverse = sigma / ch.epsilon_interface;
    const double alpha        = (rho1 - rho0) / (rho0 + rho1);

    // At the first step and right after a restart, there is no meaningful
    // previous step: use the current solution as history and dt = 0.
    const bool initial = time_handler.current_time_iteration == 0 ||
                         time_handler.current_time_iteration ==
                           time_handler.time_iteration_at_last_restart;
    const double dt = initial ? 0. : time_handler.get_current_timestep();
    const std::vector<double> coefficients =
      initial ? std::vector<double>{0., 0.} :
                time_handler.get_bdf_coefficients();
    const bool bdf2 = coefficients.size() == 3 && coefficients[2] != 0.;

    FEValues<dim>               fv(mapping,
                     dof_handler.get_fe(),
                     quadrature,
                     update_values | update_gradients |
                       update_quadrature_points | update_JxW_values);
    const unsigned int          nq = quadrature.size();
    std::vector<double>         phi(nq), old_phi(nq), older_phi(nq);
    std::vector<Tensor<1, dim>> v(nq), old_v(nq), older_v(nq), grad_phi(nq),
      old_grad_phi(nq), older_grad_phi(nq), grad_mu(nq), grad_p(nq);
    std::vector<Tensor<2, dim>> grad_v(nq);

    CHNSIntegralData result;
    result.laplace_beltrami = CahnHilliard::uses_laplace_beltrami(ch);
    std::vector<double>                mu(nq);
    std::unique_ptr<FEFaceValues<dim>> face_values;
    std::vector<Tensor<1, dim>>        face_velocity, face_gradient;
    if (result.laplace_beltrami && !ch.quasi_incompressible_periodic_box)
    {
      face_values =
        std::make_unique<FEFaceValues<dim>>(mapping,
                                            dof_handler.get_fe(),
                                            face_quadrature,
                                            update_values | update_gradients |
                                              update_normal_vectors |
                                              update_JxW_values);
      face_velocity.resize(face_quadrature.size());
      face_gradient.resize(face_quadrature.size());
    }
    auto        &sums            = result.sums;
    double       phi_min         = std::numeric_limits<double>::max();
    double       phi_max         = std::numeric_limits<double>::lowest();
    double       nodal_min       = std::numeric_limits<double>::max();
    double       nodal_max       = std::numeric_limits<double>::lowest();
    const double kappa           = ch.phase_lower_bound_penalty_coefficient;
    result.nodal_penalty_enabled = kappa > 0.;

    // Profile correction: same nodal reconstruction as the assembly.
    result.profile_correction = ch.enable_profile_correction;
    const double profile_amplitude =
      CahnHilliard::profile_correction_amplitude(ch);
    const unsigned int profile_dofs =
      result.profile_correction && !ch.enhanced_profile_correction ?
        dof_handler.get_fe().n_dofs_per_cell() :
        0;
    std::vector<CahnHilliard::ProfileInverse> profile_nodal_inverse;
    std::vector<double>                       profile_shape(profile_dofs);
    std::vector<Tensor<1, dim>>               profile_gradient(profile_dofs);

    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned())
      {
        fv.reinit(cell);
        if (profile_dofs)
          profile_nodal_inverse =
            CahnHilliard::profile_inverse_values<dim>(cell,
                                                      solution,
                                                      ordering.phi_lower);
        fv[tracer_extractor].get_function_values(solution, phi);
        fv[tracer_extractor].get_function_gradients(solution, grad_phi);
        fv[velocity_extractor].get_function_values(solution, v);
        fv[velocity_extractor].get_function_gradients(solution, grad_v);
        fv[potential_extractor].get_function_gradients(solution, grad_mu);
        if (result.laplace_beltrami)
          fv[potential_extractor].get_function_values(solution, mu);
        if (face_values)
          for (const auto f : cell->face_indices())
            if (cell->face(f)->at_boundary())
            {
              face_values->reinit(cell, f);
              (*face_values)[velocity_extractor].get_function_values(
                solution, face_velocity);
              (*face_values)[tracer_extractor].get_function_gradients(
                solution, face_gradient);
              for (unsigned int q = 0; q < face_quadrature.size(); ++q)
              {
                const auto traction =
                  CHNSSurfaceTension::stress(face_gradient[q],
                                             ch.surface_tension) *
                  face_values->normal_vector(q);
                sums[CHNSIntegralData::CapillaryPower] -=
                  (traction * face_velocity[q]) * face_values->JxW(q);
              }
            }
        fv[pressure_extractor].get_function_gradients(solution, grad_p);
        const auto &old = initial ? solution : previous_solutions.at(0);
        fv[tracer_extractor].get_function_values(old, old_phi);
        fv[tracer_extractor].get_function_gradients(old, old_grad_phi);
        fv[velocity_extractor].get_function_values(old, old_v);
        const auto &older = bdf2 ? previous_solutions.at(1) : old;
        fv[tracer_extractor].get_function_values(older, older_phi);
        fv[tracer_extractor].get_function_gradients(older, older_grad_phi);
        fv[velocity_extractor].get_function_values(older, older_v);

        for (unsigned int q = 0; q < nq; ++q)
        {
          const auto        d = ES::make_point_data(ch,
                                             rho0,
                                             rho1,
                                             eta0,
                                             eta1,
                                             coefficients,
                                             phi[q],
                                             old_phi[q],
                                             old_v[q],
                                             pp.body_force,
                                             older_phi[q],
                                             older_v[q]);
          const Point<dim> &x = fv.quadrature_point(q);
          // Gravity potential per unit mass, -g.x
          const double potential_gravity = -(pp.body_force * Tensor<1, dim>(x));
          const double old_density =
            CahnHilliard::linear_mixing(old_phi[q], rho0, rho1);
          const auto   strain    = symmetrize(grad_v[q]);
          const auto   deviator  = deviator_tensor<dim>() * strain;
          const double indicator = phi[q] < 0. ? 1. : 0.;

          // Energy components
          const double kinetic = 0.5 * d.positive_density * v[q].norm_square();
          const double bulk =
            0.25 * beta_inverse * std::pow(phi[q] * phi[q] - 1., 2);
          const double gradient = 0.5 * gamma * grad_phi[q].norm_square();
          const CHNSEnergyComponents energy{
            {{kinetic, bulk, gradient, d.density * potential_gravity}}};
          add_phase_energy(result, phi[q], fv.JxW(q), energy);
          const double old_energy =
            0.5 * d.old_positive_density * old_v[q].norm_square() +
            0.25 * beta_inverse * std::pow(old_phi[q] * old_phi[q] - 1., 2) +
            0.5 * gamma * old_grad_phi[q].norm_square() +
            old_density * potential_gravity;

          // BDF1 numerical dissipation
          const double numerical_kinetic =
            0.5 * d.old_positive_density * (v[q] - old_v[q]).norm_square();
          const double numerical_interfacial =
            0.5 * gamma * (grad_phi[q] - old_grad_phi[q]).norm_square();

          // Discrete time derivatives and powers
          const auto   grad_w     = grad_mu[q] + alpha * grad_p[q];
          const double phase_rate = d.c0 * phi[q] + d.phase_history;
          const auto   gradient_rate =
            d.c0 * grad_phi[q] + coefficients[1] * old_grad_phi[q] +
            (bdf2 ? coefficients[2] * older_grad_phi[q] : Tensor<1, dim>());
          const double mass_rate      = d.density_derivative * phase_rate;
          const double kinetic_power  = ES::inertia(v[q], d) * v[q];
          const double gradient_power = gamma * (grad_phi[q] * gradient_rate);

          // BDF2 two-level energies. They satisfy the classical BDF2
          // identities only when the current and previous steps are equal.
          const auto weighted_v = std::sqrt(d.positive_density) * v[q];
          const auto old_weighted_v =
            std::sqrt(d.old_positive_density) * old_v[q];
          const double older_positive_density = CahnHilliard::linear_mixing(
            CahnHilliard::tracer_limiter(older_phi[q]), rho0, rho1);
          const auto older_weighted_v =
            std::sqrt(older_positive_density) * older_v[q];
          const double modified_kinetic =
            0.25 * (weighted_v.norm_square() +
                    (2. * weighted_v - old_weighted_v).norm_square());
          const double old_modified_kinetic =
            0.25 * (old_weighted_v.norm_square() +
                    (2. * old_weighted_v - older_weighted_v).norm_square());
          const double modified_gradient =
            0.25 * gamma *
            (grad_phi[q].norm_square() +
             (2. * grad_phi[q] - old_grad_phi[q]).norm_square());
          const double old_modified_gradient =
            0.25 * gamma *
            (old_grad_phi[q].norm_square() +
             (2. * old_grad_phi[q] - older_grad_phi[q]).norm_square());
          const double bdf2_kinetic_remainder =
            0.25 *
            (weighted_v - 2. * old_weighted_v + older_weighted_v).norm_square();
          const double bdf2_gradient_remainder =
            0.25 * gamma *
            (grad_phi[q] - 2. * old_grad_phi[q] + older_grad_phi[q])
              .norm_square();

          double profile_work = 0., profile_flux_norm_squared = 0.;
          if (result.profile_correction)
          {
            Tensor<1, dim> flux;
            if (ch.enhanced_profile_correction)
            {
              CahnHilliard::FrozenNormal<dim> normal;
              if (ch.profile_correction_frozen_normal)
                normal = CahnHilliard::frozen_normal(old_grad_phi[q],
                                                     Tensor<2, dim>(),
                                                     ch.epsilon_interface,
                                                     false);
              const double r = strain_scaling && strain_scaling->is_ready(nq) ?
                                 strain_scaling->ratio(cell->active_cell_index(), q) :
                                 1.;
              flux           = profile_amplitude * r *
                     CahnHilliard::enhanced_profile_correction(
                       phi[q],
                       grad_phi[q],
                       Tensor<2, dim>(),
                       ch.epsilon_interface,
                       ch.profile_correction_frozen_normal ? &normal : nullptr,
                       false)
                       .flux;
            }
            else
            {
              for (unsigned int j = 0; j < profile_dofs; ++j)
              {
                profile_shape[j]    = fv[tracer_extractor].value(j, q);
                profile_gradient[j] = fv[tracer_extractor].gradient(j, q);
              }
              const auto profile =
                CahnHilliard::reconstruct_profile<dim>(profile_nodal_inverse,
                                                       profile_shape,
                                                       profile_gradient);
              flux = profile_amplitude *
                     CahnHilliard::evaluate_profile_correction<dim>(
                       profile.value,
                       profile.gradient(),
                       Tensor<2, dim>(),
                       ch.epsilon_interface,
                       false,
                       nullptr,
                       ch.profile_correction_one_sided)
                       .flux;
            }
            // In the phase row only, C does no pressure work but its mass flux
            // -rho'(phi) C does work against gravity.
            profile_work =
              initial ? 0. :
              ch.profile_correction_in_continuity ?
                        flux * grad_w :
                        flux * (grad_mu[q] -
                                d.density_derivative * pp.body_force);
            profile_flux_norm_squared = flux.norm_square();
          }

          // Same order as CHNSIntegralData::Integral
          const std::array<double, CHNSIntegralData::IntegralCount> values = {
            {phi[q],
             d.density,
             d.positive_density,
             kinetic,
             bulk + gradient,
             d.density * potential_gravity,
             2. * d.viscosity * scalar_product(deviator, deviator),
             d.mobility * grad_w.norm_square(),
             numerical_kinetic + numerical_interfacial,
             old_energy,
             old_phi[q],
             old_density,
             indicator,
             indicator * x[1],
             indicator * v[q][1],
             1.,
             numerical_kinetic,
             numerical_interfacial,
             d.density < 0. ? 1. : 0.,
             phi[q] < -1. || phi[q] > 1. ? 1. : 0.,
             std::abs(d.positive_density - d.density),
             v[q].norm_square(),
             std::pow(trace(grad_v[q]), 2),
             d.mobility * d.mobility * grad_w.norm_square(),
             phase_rate,
             mass_rate,
             kinetic_power,
             d.well_coefficient * ES::potential_derivative(phi[q], d) *
               phase_rate,
             gradient_power,
             mass_rate * potential_gravity,
             modified_kinetic,
             modified_gradient,
             bdf2_kinetic_remainder,
             bdf2_gradient_remainder,
             dt * kinetic_power - modified_kinetic + old_modified_kinetic -
               bdf2_kinetic_remainder,
             dt * gradient_power - modified_gradient + old_modified_gradient -
               bdf2_gradient_remainder,
             bulk,
             gradient,
             0.,
             0.,
             0.,
             result.laplace_beltrami ?
               mu[q] * (grad_phi[q] * v[q]) +
                 scalar_product(CHNSSurfaceTension::stress(grad_phi[q],
                                                           ch.surface_tension),
                                grad_v[q]) :
               0.,
             profile_work,
             profile_flux_norm_squared}};
          for (unsigned int k = 0; k < sums.size(); ++k)
            sums[k] += fv.JxW(q) * values[k];
          phi_min = std::min(phi_min, phi[q]);
          phi_max = std::max(phi_max, phi[q]);
        }

        if (kappa > 0.)
        {
          const auto    &fe = dof_handler.get_fe();
          Vector<double> nodes(fe.n_dofs_per_cell()),
            old_nodes(fe.n_dofs_per_cell()), older_nodes(fe.n_dofs_per_cell());
          cell->get_dof_values(solution, nodes);
          cell->get_dof_values(old, old_nodes);
          cell->get_dof_values(older, older_nodes);
          for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
            if (fe.system_to_component_index(i).first == ordering.phi_lower)
            {
              double mass = 0.;
              for (unsigned int q = 0; q < nq; ++q)
                mass += fv.JxW(q) * fv[tracer_extractor].value(i, q);
              AssertThrow(mass > 0.,
                          ExcMessage("Non-positive nodal penalty mass."));
              const auto p =
                CahnHilliard::evaluate_lower_bound_penalty(nodes[i], kappa);
              const auto old_p =
                CahnHilliard::evaluate_lower_bound_penalty(old_nodes[i], kappa);
              const double loss =
                bdf2 ?
                  0. :
                  CahnHilliard::lower_bound_penalty_dissipation(nodes[i],
                                                                old_nodes[i],
                                                                kappa);
              const double rate =
                coefficients[0] * nodes[i] + coefficients[1] * old_nodes[i] +
                (bdf2 ? coefficients[2] * older_nodes[i] : 0.);
              sums[CHNSIntegralData::PenaltyEnergy] += mass * p.energy;
              sums[CHNSIntegralData::PenaltyTemporalPower] +=
                mass * p.derivative * rate;
              sums[CHNSIntegralData::PenaltyNumericalLoss] += mass * loss;
              sums[CHNSIntegralData::BulkEnergy] += mass * p.energy;
              sums[CHNSIntegralData::InterfacialEnergy] += mass * p.energy;
              sums[CHNSIntegralData::OldEnergy] += mass * old_p.energy;
              sums[CHNSIntegralData::BulkTemporalPower] +=
                mass * p.derivative * rate;
              sums[CHNSIntegralData::NumericalEnergyLoss] += mass * loss;
              sums[CHNSIntegralData::NumericalInterfacialLoss] += mass * loss;
              CHNSEnergyComponents nodal_energy;
              nodal_energy.values[CHNSEnergyComponents::Bulk] = p.energy;
              add_phase_energy(result, nodes[i], mass, nodal_energy);
              nodal_min = std::min(nodal_min, nodes[i]);
              nodal_max = std::max(nodal_max, nodes[i]);
            }
        }
      }

    const MPI_Comm communicator = dof_handler.get_mpi_communicator();
    sum_chns_integrals(result, communicator);
    result.phi_min = Utilities::MPI::min(phi_min, communicator);
    result.phi_max = Utilities::MPI::max(phi_max, communicator);
    if (kappa > 0.)
    {
      result.phi_min_nodal = Utilities::MPI::min(nodal_min, communicator);
      result.phi_max_nodal = Utilities::MPI::max(nodal_max, communicator);
    }
    return result;
  }

  template CHNSIntegralData compute_chns_integrals<2, LA::ParVectorType>(
    const Parameters::CahnHilliard<2> &,
    const Parameters::PhysicalProperties<2> &,
    const ComponentOrdering &,
    const DoFHandler<2> &,
    const Mapping<2> &,
    const Quadrature<2> &,
    const Quadrature<1> &,
    const LA::ParVectorType &,
    const std::vector<LA::ParVectorType> &,
    const TimeHandler &,
    const CahnHilliard::ProfileCorrectionStrainScaling<2> *);
  template CHNSIntegralData compute_chns_integrals<3, LA::ParVectorType>(
    const Parameters::CahnHilliard<3> &,
    const Parameters::PhysicalProperties<3> &,
    const ComponentOrdering &,
    const DoFHandler<3> &,
    const Mapping<3> &,
    const Quadrature<3> &,
    const Quadrature<2> &,
    const LA::ParVectorType &,
    const std::vector<LA::ParVectorType> &,
    const TimeHandler &,
    const CahnHilliard::ProfileCorrectionStrainScaling<3> *);
} // namespace PostProcessingTools
