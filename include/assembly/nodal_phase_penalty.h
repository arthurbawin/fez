#ifndef NODAL_PHASE_PENALTY_H
#define NODAL_PHASE_PENALTY_H

#include <cahn_hilliard.h>
#include <deal.II/fe/fe.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

namespace Assembly
{
  /**
   * Add -sum_i m_i g'(phi_i) chi_i to the potential residual.
   * The RHS stores minus the residual; its contribution has a positive sign.
   * Masses and values use the local mixed-element DoF numbering.
   */
  template <int dim>
  void add_nodal_phase_penalty(const dealii::FiniteElement<dim> &fe,
                               const unsigned int phase_component,
                               const unsigned int potential_component,
                               const dealii::Vector<double> &masses,
                               const dealii::Vector<double> &values,
                               const double                  kappa,
                               dealii::FullMatrix<double>   *matrix,
                               dealii::Vector<double>       *rhs)
  {
    using namespace dealii;
    if (kappa == 0.)
      return;
    AssertDimension(masses.size(), fe.n_dofs_per_cell());
    AssertDimension(values.size(), fe.n_dofs_per_cell());
    for (unsigned int i = 0; i < fe.n_dofs_per_cell(); ++i)
    {
      const auto component = fe.system_to_component_index(i);
      if (component.first != phase_component)
        continue;
      const auto j =
        fe.component_to_system_index(potential_component, component.second);
      AssertThrow(masses[i] > 0.,
                  ExcMessage(
                    "Nodal phase penalty requires positive lumped masses."));
      const auto penalty =
        CahnHilliard::evaluate_lower_bound_penalty(values[i], kappa);
      if (rhs)
        (*rhs)(j) += masses[i] * penalty.derivative;
      if (matrix)
        (*matrix)(j, i) -= masses[i] * penalty.tangent;
    }
  }
} // namespace Assembly

#endif
