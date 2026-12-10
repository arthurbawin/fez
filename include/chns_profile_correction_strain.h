#ifndef CHNS_PROFILE_CORRECTION_STRAIN_H
#define CHNS_PROFILE_CORRECTION_STRAIN_H

#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/petsc_precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/numerics/data_component_interpretation.h>
#include <types.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

/**
 * Strain scaling of the profile correction.
 *
 * A normal strain n.grad(u).n of the flow spreads the isolines of the
 * interface, while the correction of coefficient K restores the isoline phi at
 * the rate 2 K gain(phi) / eps^2 (see profile_correction_gain). Where the flow
 * stretches the interface faster than the correction restores the target
 * isoline, the coefficient is scaled locally by
 *
 *   r = max(1, safety * strain / reference),
 *
 * with reference = 2 K gain(target) / eps^2, so that the target isoline is
 * held. There is no upper bound: r only follows the measured strain. The
 * coefficient becomes K r, and grad(r) enters the divergence of the flux so
 * that mass is conserved.
 */
namespace CahnHilliard
{
  using namespace dealii;

  struct StrainScalingParameters
  {
    // |phi| of the isoline to hold. The strain is measured where |phi| is
    // below this value.
    double target_iso = 0.9999;
    // Ratio between the strain held at the target isoline and the measured
    // stretching.
    double safety = 2.;
    // Strain held by the unscaled correction at the target isoline.
    double reference = 1.;
  };

  // Bound of |phi| in psi = atanh(phi), well outside the core of the profile.
  constexpr double strain_scaling_psi_bound = 0.995;

  /**
   * Gradient of psi = atanh(phi), with phi clamped to the bound. Its direction
   * is the normal of the interface, and it is constant on a planar tanh
   * profile, whatever its width.
   */
  template <int dim>
  Tensor<1, dim> psi_gradient(const double phi, const Tensor<1, dim> &gradient)
  {
    const double p =
      std::clamp(phi, -strain_scaling_psi_bound, strain_scaling_psi_bound);
    return gradient / (1. - p * p);
  }

  /**
   * Ratio r computed from the last accepted state, then frozen over the time
   * step. The steps are:
   * 1. normal n from the recovered (lumped L2 projection on the linear
   *    field) gradient of psi, smoother than grad(phi) in the tails;
   * 2. normal strain n.grad(u).n averaged per cell over |phi| < target, and
   *    raw excess max(0, safety * strain / reference - 1) per cell;
   * 3. dilation of the excess over about epsilon (maximum over the cells
   *    sharing a vertex), so that a peak one cell wide is not diluted;
   * 4. Helmholtz smoothing r - (eps/2)^2 lap(r) = source on the linear
   *    field, so that r and grad(r) are continuous.
   *
   * The values and gradients of r at the assembly quadrature points are
   * tabulated per active cell. The table is discarded whenever the mesh
   * changes, and recomputed at the next update.
   */
  template <int dim>
  class ProfileCorrectionStrainScaling
  {
  public:
    struct Statistics
    {
      double max_strain = 0.;
      double max_ratio  = 1.;
    };

    ProfileCorrectionStrainScaling(const Triangulation<dim>      &tria,
                                   const StrainScalingParameters &params)
      : parameters(params)
      , dofs(tria)
    {
      connection =
        tria.signals.any_change.connect([this]() { n_q_points = 0; });
    }

    ~ProfileCorrectionStrainScaling() { connection.disconnect(); }

    const Triangulation<dim> &get_triangulation() const
    {
      return dofs.get_triangulation();
    }

    /**
     * True if the ratio was computed on the current mesh for a quadrature of
     * n_q points.
     */
    bool is_ready(const unsigned int n_q) const
    {
      return n_q_points > 0 && n_q == n_q_points;
    }

    /**
     * Strain held by the unscaled correction, which follows its amplitude.
     */
    void set_reference(const double strain) { parameters.reference = strain; }

    /**
     * Ratio r and its gradient at quadrature point q of an active cell.
     */
    double ratio(const unsigned int cell_index, const unsigned int q) const
    {
      return ratio_q[cell_index * n_q_points + q];
    }

    const Tensor<1, dim> &ratio_gradient(const unsigned int cell_index,
                                         const unsigned int q) const
    {
      return ratio_gradient_q[cell_index * n_q_points + q];
    }

    /**
     * Recompute r from the phase field and the velocity (first component
     * velocity_component) stored in solution.
     */
    template <typename VectorType>
    Statistics update(const DoFHandler<dim> &source,
                      const Mapping<dim>    &mapping,
                      const Quadrature<dim> &quadrature,
                      const VectorType      &solution,
                      const unsigned int     phase_component,
                      const unsigned int     velocity_component,
                      const double           epsilon)
    {
      const auto &tria    = dofs.get_triangulation();
      const auto  comm    = source.get_mpi_communicator();
      const bool  simplex = source.get_fe().reference_cell().is_simplex();
      if (!fe)
      {
        if (simplex)
          fe = std::make_unique<FE_SimplexP<dim>>(1);
        else
          fe = std::make_unique<FE_Q<dim>>(1);
      }
      dofs.distribute_dofs(*fe);
      const IndexSet owned    = dofs.locally_owned_dofs();
      const IndexSet relevant = DoFTools::extract_locally_relevant_dofs(dofs);
      AffineConstraints<double> constraints(owned, relevant);
      DoFTools::make_hanging_node_constraints(dofs, constraints);
      constraints.close();

      const FEValuesExtractors::Scalar     phase(phase_component);
      const FEValuesExtractors::Vector     velocity(velocity_component);
      FEValues<dim>                        values(mapping,
                           source.get_fe(),
                           quadrature,
                           update_values | update_gradients |
                             update_JxW_values);
      FEValues<dim>                        linear(mapping,
                           *fe,
                           quadrature,
                           update_values | update_gradients |
                             update_JxW_values);
      const unsigned int                   n_q    = quadrature.size();
      const unsigned int                   n_dofs = fe->n_dofs_per_cell();
      std::vector<double>                  phi(n_q);
      std::vector<Tensor<1, dim>>          gradients(n_q);
      std::vector<Tensor<2, dim>>          velocity_gradients(n_q);
      std::vector<types::global_dof_index> indices(n_dofs);

      // 1. Recovered gradient of psi: lumped L2 projection on the linear
      // field.
      std::array<LA::ParVectorType, dim> recovered;
      {
        LA::ParVectorType                  mass(owned, comm);
        std::array<LA::ParVectorType, dim> projected;
        Vector<double>                     local_mass(n_dofs);
        std::array<Vector<double>, dim>    local_gradient;
        for (unsigned int d = 0; d < dim; ++d)
        {
          projected[d].reinit(owned, comm);
          local_gradient[d].reinit(n_dofs);
        }
        for (const auto &cell : dofs.active_cell_iterators())
          if (cell->is_locally_owned())
          {
            values.reinit(cell->as_dof_handler_iterator(source));
            values[phase].get_function_values(solution, phi);
            values[phase].get_function_gradients(solution, gradients);
            linear.reinit(cell);
            local_mass = 0.;
            for (unsigned int d = 0; d < dim; ++d)
              local_gradient[d] = 0.;
            for (unsigned int q = 0; q < n_q; ++q)
            {
              const auto psi = psi_gradient<dim>(phi[q], gradients[q]);
              for (unsigned int i = 0; i < n_dofs; ++i)
              {
                const double m = linear.shape_value(i, q) * linear.JxW(q);
                local_mass(i) += m;
                for (unsigned int d = 0; d < dim; ++d)
                  local_gradient[d](i) += psi[d] * m;
              }
            }
            cell->get_dof_indices(indices);
            constraints.distribute_local_to_global(local_mass, indices, mass);
            for (unsigned int d = 0; d < dim; ++d)
              constraints.distribute_local_to_global(local_gradient[d],
                                                     indices,
                                                     projected[d]);
          }
        mass.compress(VectorOperation::add);
        for (unsigned int d = 0; d < dim; ++d)
        {
          projected[d].compress(VectorOperation::add);
          LA::ParVectorType nodal(owned, comm);
          // Constrained (hanging) dofs received nothing and are interpolated.
          for (const auto i : owned)
          {
            const double m = mass[i];
            if (m > 0.)
              nodal[i] = static_cast<double>(projected[d][i]) / m;
          }
          nodal.compress(VectorOperation::insert);
          constraints.distribute(nodal);
          recovered[d].reinit(owned, relevant, comm);
          recovered[d] = nodal;
        }
      }

      // 2. Normal strain per cell and raw excess of the ratio.
      const unsigned int                   n_cells = tria.n_active_cells();
      std::vector<double>                  excess(n_cells, 0.);
      std::array<std::vector<double>, dim> recovered_values;
      for (unsigned int d = 0; d < dim; ++d)
        recovered_values[d].resize(n_q);
      strain_cell.reinit(n_cells);
      double     h_min = std::numeric_limits<double>::max();
      Statistics stats;
      for (const auto &cell : dofs.active_cell_iterators())
        if (cell->is_locally_owned())
        {
          values.reinit(cell->as_dof_handler_iterator(source));
          values[phase].get_function_values(solution, phi);
          values[velocity].get_function_gradients(solution, velocity_gradients);
          linear.reinit(cell);
          for (unsigned int d = 0; d < dim; ++d)
            linear.get_function_values(recovered[d], recovered_values[d]);
          h_min         = std::min(h_min, cell->minimum_vertex_distance());
          double strain = 0., measure = 0.;
          for (unsigned int q = 0; q < n_q; ++q)
          {
            Tensor<1, dim> n;
            for (unsigned int d = 0; d < dim; ++d)
              n[d] = recovered_values[d][q];
            const double norm = n.norm();
            if (std::abs(phi[q]) >= parameters.target_iso || norm == 0.)
              continue;
            n /= norm;
            strain += n * (velocity_gradients[q] * n) * values.JxW(q);
            measure += values.JxW(q);
          }
          if (measure > 0.)
            strain /= measure;
          const unsigned int index = cell->active_cell_index();
          strain_cell[index]       = strain;
          stats.max_strain         = std::max(stats.max_strain, strain);
          // Only the stretching spreads the isolines.
          excess[index] =
            std::max(0.,
                     parameters.safety * strain / parameters.reference - 1.);
        }
      h_min            = Utilities::MPI::min(h_min, comm);
      stats.max_strain = Utilities::MPI::max(stats.max_strain, comm);

      // 3. Dilation over about epsilon. Each layer takes the maximum over the
      // cells sharing a vertex, ghost values being refreshed before each layer.
      const unsigned int n_layers =
        std::clamp(static_cast<unsigned int>(std::ceil(epsilon / h_min)),
                   1u,
                   3u);
      const auto vertex_to_cells = GridTools::vertex_to_cell_map(tria);
      for (unsigned int layer = 0; layer < n_layers; ++layer)
      {
        GridTools::exchange_cell_data_to_ghosts<double>(
          dofs,
          [&](const typename DoFHandler<dim>::active_cell_iterator &cell)
            -> std::optional<double> {
            return excess[cell->active_cell_index()];
          },
          [&](const typename DoFHandler<dim>::active_cell_iterator &cell,
              const double                                         &data) {
            excess[cell->active_cell_index()] = data;
          });
        auto dilated = excess;
        for (const auto &cell : tria.active_cell_iterators())
          if (cell->is_locally_owned())
          {
            auto &e = dilated[cell->active_cell_index()];
            for (const unsigned int v : cell->vertex_indices())
              for (const auto &neighbor :
                   vertex_to_cells[cell->vertex_index(v)])
                e = std::max(e, excess[neighbor->active_cell_index()]);
          }
        excess = std::move(dilated);
      }

      // 4. Helmholtz smoothing with the dilated cell values as source.
      LA::ParVectorType smoothed(owned, comm);
      {
        DynamicSparsityPattern dsp(relevant);
        DoFTools::make_sparsity_pattern(dofs, dsp, constraints, false);
        SparsityTools::distribute_sparsity_pattern(dsp, owned, comm, relevant);
        LA::ParMatrixType matrix;
        matrix.reinit(owned, owned, dsp, comm);
        LA::ParVectorType  rhs(owned, comm);
        const double       ell2 = 0.25 * epsilon * epsilon;
        FullMatrix<double> local_matrix(n_dofs, n_dofs);
        Vector<double>     local_rhs(n_dofs);
        for (const auto &cell : dofs.active_cell_iterators())
          if (cell->is_locally_owned())
          {
            linear.reinit(cell);
            local_matrix   = 0.;
            local_rhs      = 0.;
            const double e = excess[cell->active_cell_index()];
            for (unsigned int q = 0; q < n_q; ++q)
              for (unsigned int i = 0; i < n_dofs; ++i)
              {
                const double phi_i = linear.shape_value(i, q);
                for (unsigned int j = 0; j < n_dofs; ++j)
                  local_matrix(i, j) += (phi_i * linear.shape_value(j, q) +
                                         ell2 * (linear.shape_grad(i, q) *
                                                 linear.shape_grad(j, q))) *
                                        linear.JxW(q);
                local_rhs(i) += e * phi_i * linear.JxW(q);
              }
            cell->get_dof_indices(indices);
            constraints.distribute_local_to_global(
              local_matrix, local_rhs, indices, matrix, rhs);
          }
        matrix.compress(VectorOperation::add);
        rhs.compress(VectorOperation::add);
        if (rhs.l2_norm() > 0.)
        {
          SolverControl control(1000, 1e-10 * rhs.l2_norm());
          LA::SolverCG  cg(control);
          PETScWrappers::PreconditionBlockJacobi preconditioner(matrix);
          cg.solve(matrix, smoothed, rhs, preconditioner);
        }
      }

      // r = 1 + smoothed excess. The smoothing of a nonnegative source may
      // leave round-off negative values, removed here.
      LA::ParVectorType ratio_owned(owned, comm);
      for (const auto i : owned)
        ratio_owned[i] = 1. + std::max(0., static_cast<double>(smoothed[i]));
      ratio_owned.compress(VectorOperation::insert);
      constraints.distribute(ratio_owned);
      ratio_field.reinit(owned, relevant, comm);
      ratio_field = ratio_owned;

      // Tabulate r and its gradient at the assembly quadrature points.
      ratio_q.assign(n_cells * n_q, 1.);
      ratio_gradient_q.assign(n_cells * n_q, Tensor<1, dim>());
      std::vector<double>         ratio_values(n_q);
      std::vector<Tensor<1, dim>> ratio_gradients(n_q);
      for (const auto &cell : dofs.active_cell_iterators())
        if (cell->is_locally_owned())
        {
          linear.reinit(cell);
          linear.get_function_values(ratio_field, ratio_values);
          linear.get_function_gradients(ratio_field, ratio_gradients);
          const unsigned int offset = cell->active_cell_index() * n_q;
          for (unsigned int q = 0; q < n_q; ++q)
          {
            ratio_q[offset + q]          = ratio_values[q];
            ratio_gradient_q[offset + q] = ratio_gradients[q];
            stats.max_ratio = std::max(stats.max_ratio, ratio_values[q]);
          }
        }
      n_q_points      = n_q;
      stats.max_ratio = Utilities::MPI::max(stats.max_ratio, comm);
      return stats;
    }

    /**
     * Add the normal strain per cell and the ratio r to an output object
     * exposing add_data_vector and add_cell_data_vector.
     */
    template <typename OutputType>
    void add_data(OutputType &output) const
    {
      if (n_q_points == 0)
        return;
      output.add_cell_data_vector(strain_cell, "interface_normal_strain");
      output.add_data_vector(
        dofs,
        ratio_field,
        std::vector<std::string>{"profile_correction_strain_ratio"},
        std::vector<DataComponentInterpretation::DataComponentInterpretation>{
          DataComponentInterpretation::component_is_scalar});
    }

  private:
    StrainScalingParameters             parameters;
    std::unique_ptr<FiniteElement<dim>> fe;
    DoFHandler<dim>                     dofs;
    // Normal strain per cell, and r on the linear field.
    Vector<float>               strain_cell;
    LA::ParVectorType           ratio_field;
    std::vector<double>         ratio_q;
    std::vector<Tensor<1, dim>> ratio_gradient_q;
    unsigned int                n_q_points = 0;
    boost::signals2::connection connection;
  };
} // namespace CahnHilliard

#endif
