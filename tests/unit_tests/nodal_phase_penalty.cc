#include <assembly/nodal_phase_penalty.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>

#include "../tests.h"

using namespace dealii;

void check(const double a, const double b, const double tol = 2e-8)
{
  AssertThrow(std::abs(a - b) <= tol * std::max({1., std::abs(a), std::abs(b)}),
              ExcMessage("Nodal penalty check failed."));
}

template <int dim>
void test(const bool simplex)
{
  Triangulation<dim> tria;
  GridGenerator::hyper_cube(tria);
  if (simplex)
    GridGenerator::convert_hypercube_to_simplex_mesh(tria, tria);
  std::unique_ptr<FiniteElement<dim>> scalar, velocity;
  std::unique_ptr<Mapping<dim>>       mapping;
  Quadrature<dim>                     quadrature;
  if (simplex)
  {
    scalar     = std::make_unique<FE_SimplexP<dim>>(1);
    velocity   = std::make_unique<FE_SimplexP<dim>>(2);
    mapping    = std::make_unique<MappingFE<dim>>(FE_SimplexP<dim>(1));
    quadrature = QGaussSimplex<dim>(3);
  }
  else
  {
    scalar     = std::make_unique<FE_Q<dim>>(1);
    velocity   = std::make_unique<FE_Q<dim>>(2);
    mapping    = std::make_unique<MappingQ1<dim>>();
    quadrature = QGauss<dim>(3);
  }
  FESystem<dim>   fe(*velocity, dim, *scalar, 3);
  DoFHandler<dim> dofs(tria);
  dofs.distribute_dofs(fe);
  FEValues<dim> fv(*mapping, fe, quadrature, update_values | update_JxW_values);
  fv.reinit(dofs.begin_active());
  const unsigned int phi = dim + 1, mu = dim + 2, n = fe.n_dofs_per_cell();
  const FEValuesExtractors::Scalar extractor(phi);
  Vector<double>                   masses(n), values(n), rhs(n);
  FullMatrix<double>               matrix(n, n);
  unsigned int                     first  = numbers::invalid_unsigned_int;
  double                           volume = 0., mass_sum = 0.;
  for (unsigned int q = 0; q < quadrature.size(); ++q)
    volume += fv.JxW(q);
  for (unsigned int i = 0; i < n; ++i)
    if (fe.system_to_component_index(i).first == phi)
    {
      first     = std::min(first, i);
      values[i] = 1.;
      for (unsigned int q = 0; q < quadrature.size(); ++q)
        masses[i] += fv.JxW(q) * fv[extractor].value(i, q);
      AssertThrow(masses[i] > 0., ExcInternalError());
      mass_sum += masses[i];
    }
  check(mass_sum, volume, 1e-12);
  values[first] = -1.0001;
  // This undershoot is invisible to all interior quadrature points.
  for (unsigned int q = 0; q < quadrature.size(); ++q)
  {
    double phase = 0.;
    for (unsigned int i = 0; i < n; ++i)
      phase += values[i] * fv[extractor].value(i, q);
    AssertThrow(phase > -1., ExcInternalError());
  }
  Assembly::add_nodal_phase_penalty(
    fe, phi, mu, masses, values, 1e5, &matrix, &rhs);
  const auto row =
    fe.component_to_system_index(mu,
                                 fe.system_to_component_index(first).second);
  check(matrix(row, first), -1e5 * masses[first]);
  check(rhs(row), -10. * masses[first]);
  AssertThrow(rhs.l2_norm() > 0., ExcInternalError());
  for (unsigned int j = 0; j < n; ++j)
  {
    auto         plus = values, minus = values;
    const double h = 1e-7;
    plus[j] += h;
    minus[j] -= h;
    Vector<double> rp(n), rm(n);
    Assembly::add_nodal_phase_penalty(
      fe, phi, mu, masses, plus, 1e5, nullptr, &rp);
    Assembly::add_nodal_phase_penalty(
      fe, phi, mu, masses, minus, 1e5, nullptr, &rm);
    for (unsigned int i = 0; i < n; ++i)
    {
      check(matrix(i, j), -(rp[i] - rm[i]) / (2 * h));
      if (i != row || j != first)
        check(matrix(i, j), 0.);
    }
  }
  matrix = 0.;
  rhs    = 0.;
  Assembly::add_nodal_phase_penalty(
    fe, phi, mu, masses, values, 0., &matrix, &rhs);
  check(matrix.frobenius_norm(), 0.);
  check(rhs.l2_norm(), 0.);
  deallog << "dim " << dim << (simplex ? " simplex" : " hypercube")
          << ": positive lumped masses, nodal undershoot detection, mixed "
             "Jacobian and disabled limit OK"
          << std::endl;
}

int main()
{
  initlog();
  for (const double kappa : {0., 1e3, 1e5})
    for (const double a : {-1.1, -1.00004, -1., -0.7})
      for (const double b : {-1.2, -1., -0.8})
      {
        const auto   pa = CahnHilliard::evaluate_lower_bound_penalty(a, kappa);
        const auto   pb = CahnHilliard::evaluate_lower_bound_penalty(b, kappa);
        const double loss =
          CahnHilliard::lower_bound_penalty_dissipation(a, b, kappa);
        AssertThrow(loss >= 0., ExcInternalError());
        check(pa.derivative * (a - b), pa.energy - pb.energy + loss, 1e-12);
        check(pa.tangent, a < -1. ? kappa : 0.);
      }
  deallog << "One-sided penalty and non-negative BDF1 convexity remainder OK"
          << std::endl;
  test<2>(true);
  test<2>(false);
  test<3>(true);
  test<3>(false);
}
