
#include <deal.II/base/point.h>
#include <deal.II/base/tensor.h>
#include <preset_mms.h>

#include <iomanip>

namespace ManufacturedSolutions
{
  using namespace dealii;

  double S_quintic(const double x)
  {
    return 6. * pow(x, 5) - 15. * pow(x, 4) + 10 * pow(x, 3);
  }

  double dS_quintic(const double x)
  {
    return 30. * (x - 1.) * (x - 1.) * x * x;
  }

  double d2S_quintic(const double x)
  {
    return 60. * x * (2. * x * x - 3. * x + 1.);
  }

  /**
   * Radial kernel (spherical in 3D).
   * If cylinderical = true, then the radius is only computed w.r.t. x and y,
   * that is, it becomes a cylinderical kernel aligned with e_z.
   */
  template <int dim>
  double kernel_fun(const Point<dim> &p,
                    const Point<dim> &center,
                    const double      R0,
                    const double      R1,
                    const bool        cylindrical = false)
  {
    const Tensor<1, dim> d = p - center;
    const double r = cylindrical ? sqrt(d[0] * d[0] + d[1] * d[1]) : d.norm();
    if (r <= R0)
      return 1.;
    if (R0 < r && r <= R1)
      return 1. - S_quintic((r - R0) / (R1 - R0));
    else
      return 0.;
  }

  template <int dim>
  double dr_kernel(const Point<dim> &p,
                   const Point<dim> &center,
                   const double      R0,
                   const double      R1,
                   const bool        cylindrical = false)
  {
    const Tensor<1, dim> d = p - center;
    const double r = cylindrical ? sqrt(d[0] * d[0] + d[1] * d[1]) : d.norm();
    if (R0 < r && r <= R1)
      return -dS_quintic((r - R0) / (R1 - R0)) / (R1 - R0);
    else
      return 0.;
  }

  template <int dim>
  double d2r_kernel(const Point<dim> &p,
                    const Point<dim> &center,
                    const double      R0,
                    const double      R1,
                    const bool        cylindrical = false)
  {
    const Tensor<1, dim> d = p - center;
    const double r = cylindrical ? sqrt(d[0] * d[0] + d[1] * d[1]) : d.norm();
    if (R0 < r && r <= R1)
      return -d2S_quintic((r - R0) / (R1 - R0)) / (R1 - R0) / (R1 - R0);
    else
      return 0.;
  }

  template <int dim>
  double dxi_kernel(const Point<dim>  &p,
                    const Point<dim>  &center,
                    const double       R0,
                    const double       R1,
                    const unsigned int component,
                    const bool         cylindrical = false)
  {
    if (cylindrical && component == dim - 1)
      // Cylindrical kernel does not depend on z
      return 0.;
    const Tensor<1, dim> d = p - center;
    const double r = cylindrical ? sqrt(d[0] * d[0] + d[1] * d[1]) : d.norm();
    if (r < 1e-14)
      return 0.;
    return dr_kernel(p, center, R0, R1, cylindrical) *
           (p[component] - center[component]) / r;
  }

  template <int dim>
  double d2xij_kernel(const Point<dim>  &p,
                      const Point<dim>  &center,
                      const double       R0,
                      const double       R1,
                      const unsigned int comp_i,
                      const unsigned int comp_j,
                      const bool         cylindrical = false)
  {
    if (cylindrical && ((comp_i == dim - 1) || (comp_j == dim - 1)))
      // Cylindrical kernel does not depend on z
      return 0.;
    const Tensor<1, dim> d = p - center;
    const double r = cylindrical ? sqrt(d[0] * d[0] + d[1] * d[1]) : d.norm();
    if (r < 1e-14)
      return 0.;

    const double dij = (comp_i == comp_j);
    return d2r_kernel(p, center, R0, R1, cylindrical) *
             (d[comp_i] * d[comp_j] / (r * r)) +
           dr_kernel(p, center, R0, R1, cylindrical) *
             (dij / r - d[comp_i] * d[comp_j] / (r * r * r));
  }

  /**
   * VectorRadialKernel
   */
  template <int dim>
  double VectorRadialKernel<dim>::value(const Point<dim>  &p,
                                        const unsigned int component) const
  {
    return V[component] * time_function->value(p) *
           kernel_fun(p, center, R0, R1, cylindrical);
  }

  template <int dim>
  double
  VectorRadialKernel<dim>::time_derivative(const Point<dim>  &p,
                                           const unsigned int component) const
  {
    return V[component] * time_function->time_derivative(p) *
           kernel_fun(p, center, R0, R1, cylindrical);
  }

  template <int dim>
  Tensor<1, dim>
  VectorRadialKernel<dim>::gradient(const Point<dim>  &p,
                                    const unsigned int component) const
  {
    Tensor<1, dim> grad;
    for (unsigned int d = 0; d < dim; ++d)
      grad[d] = V[component] * time_function->value(p) *
                dxi_kernel(p, center, R0, R1, d, cylindrical);
    return grad;
  }

  template <int dim>
  SymmetricTensor<2, dim>
  VectorRadialKernel<dim>::hessian(const Point<dim>  &p,
                                   const unsigned int component) const
  {
    SymmetricTensor<2, dim> hess;
    for (unsigned int di = 0; di < dim; ++di)
      for (unsigned int dj = di; dj < dim; ++dj)
        hess[di][dj] = d2xij_kernel(p, center, R0, R1, di, dj, cylindrical);
    hess *= V[component] * time_function->value(p);
    return hess;
  }

  template class VectorRadialKernel<2>;
  template class VectorRadialKernel<3>;

  /**
   * VectorOneMinusRadialKernel
   */
  template <int dim>
  double
  VectorOneMinusRadialKernel<dim>::value(const Point<dim>  &p,
                                         const unsigned int component) const
  {
    return V[component] * time_function->value(p) *
           (1. - kernel_fun(p, center, R0, R1, cylindrical));
  }

  template <int dim>
  double VectorOneMinusRadialKernel<dim>::time_derivative(
    const Point<dim>  &p,
    const unsigned int component) const
  {
    return V[component] * time_function->time_derivative(p) *
           (1. - kernel_fun(p, center, R0, R1, cylindrical));
  }

  template <int dim>
  Tensor<1, dim>
  VectorOneMinusRadialKernel<dim>::gradient(const Point<dim>  &p,
                                            const unsigned int component) const
  {
    Tensor<1, dim> grad;
    for (unsigned int d = 0; d < dim; ++d)
      grad[d] = -V[component] * time_function->value(p) *
                dxi_kernel(p, center, R0, R1, d, cylindrical);
    return grad;
  }

  template <int dim>
  SymmetricTensor<2, dim>
  VectorOneMinusRadialKernel<dim>::hessian(const Point<dim>  &p,
                                           const unsigned int component) const
  {
    SymmetricTensor<2, dim> hess;
    for (unsigned int di = 0; di < dim; ++di)
      for (unsigned int dj = di; dj < dim; ++dj)
        hess[di][dj] = -d2xij_kernel(p, center, R0, R1, di, dj, cylindrical);
    hess *= V[component] * time_function->value(p);
    return hess;
  }

  template class VectorOneMinusRadialKernel<2>;
  template class VectorOneMinusRadialKernel<3>;

  /**
   * BodyFrameRadialKernel
   */
  template <int dim>
  BodyFrameRadialKernel<dim>::BodyFrameRadialKernel(
    std::shared_ptr<ParsedFunctionSDBase<dim>> time_function,
    const Point<dim>                          &center,
    const double                               R0,
    const double                               R1,
    const bool                                 cylindrical)
    : MMSFunction<dim>(dim)
    , time_function(time_function)
    , center(center)
    , R0(R0)
    , R1(R1)
    , cylindrical(cylindrical)
  {
    AssertThrow(0. <= R0 && R0 < R1,
                ExcMessage("The radii of the body frame radial kernel should "
                           "satisfy 0 <= r0 < r1."));
    AssertThrow(!cylindrical || dim == 3,
                ExcMessage("The cylindrical body frame radial kernel is only "
                           "defined in 3D."));
    this->check_derivatives();
  }

  template <int dim>
  Tensor<1, dim>
  BodyFrameRadialKernel<dim>::radial_vector(const Point<dim> &p) const
  {
    Tensor<1, dim> d = p - center;
    if (cylindrical)
      d[dim - 1] = 0.;
    return d;
  }

  template <int dim>
  std::array<double, 3>
  BodyFrameRadialKernel<dim>::profile(const Point<dim> &p) const
  {
    const double sigma =
      (radial_vector(p).norm_square() - R0 * R0) / (R1 * R1 - R0 * R0);
    const double m = 1. - sigma;
    if (m <= 0.)
      return {{1., 0., 0.}};
    const double m4 = m * m * m * m;
    return {{1. - m4 * m * m, 6. * m4 * m, -30. * m4}};
  }

  template <int dim>
  double BodyFrameRadialKernel<dim>::value(const Point<dim>  &p,
                                           const unsigned int component) const
  {
    return time_function->value(p, component) * profile(p)[0];
  }

  template <int dim>
  double BodyFrameRadialKernel<dim>::time_derivative(
    const Point<dim>  &p,
    const unsigned int component) const
  {
    return time_function->time_derivative(p, component) * profile(p)[0];
  }

  template <int dim>
  double BodyFrameRadialKernel<dim>::time_second_derivative(
    const Point<dim>  &p,
    const unsigned int component) const
  {
    return time_function->time_second_derivative(p, component) * profile(p)[0];
  }

  template <int dim>
  double BodyFrameRadialKernel<dim>::time_third_derivative(
    const Point<dim>  &p,
    const unsigned int component) const
  {
    return time_function->time_third_derivative(p, component) * profile(p)[0];
  }

  /**
   * grad(B) = B'(sigma) grad(sigma), with grad(sigma) = 2 d / (R1^2 - R0^2)
   * and d the radial vector.
   */
  template <int dim>
  Tensor<1, dim>
  BodyFrameRadialKernel<dim>::gradient(const Point<dim>  &p,
                                       const unsigned int component) const
  {
    const double c = 2. / (R1 * R1 - R0 * R0);
    return time_function->value(p, component) * profile(p)[1] * c *
           radial_vector(p);
  }

  /**
   * hess(B) = B''(sigma) grad(sigma) x grad(sigma) + B'(sigma) hess(sigma),
   * with hess(sigma) = 2 P / (R1^2 - R0^2) and P the identity (without the
   * z-z entry if cylindrical).
   */
  template <int dim>
  SymmetricTensor<2, dim>
  BodyFrameRadialKernel<dim>::hessian(const Point<dim>  &p,
                                      const unsigned int component) const
  {
    const double                c = 2. / (R1 * R1 - R0 * R0);
    const Tensor<1, dim>        d = radial_vector(p);
    const std::array<double, 3> B = profile(p);

    SymmetricTensor<2, dim> hess;
    for (unsigned int di = 0; di < dim; ++di)
      for (unsigned int dj = di; dj < dim; ++dj)
        hess[di][dj] = B[2] * c * c * d[di] * d[dj];
    for (unsigned int di = 0; di < (cylindrical ? dim - 1 : dim); ++di)
      hess[di][di] += B[1] * c;
    hess *= time_function->value(p, component);
    return hess;
  }

  template class BodyFrameRadialKernel<2>;
  template class BodyFrameRadialKernel<3>;

  /**
   * PositionRadialKernel
   */
  template <int dim>
  double PositionRadialKernel<dim>::value(const Point<dim>  &p,
                                          const unsigned int component) const
  {
    return p[component] + time_function->value(p) * translation[component] *
                            kernel_fun(p, center, R0, R1, cylindrical);
  }

  template <int dim>
  double
  PositionRadialKernel<dim>::time_derivative(const Point<dim>  &p,
                                             const unsigned int component) const
  {
    return time_function->time_derivative(p) * translation[component] *
           kernel_fun(p, center, R0, R1, cylindrical);
  }

  template <int dim>
  Tensor<1, dim>
  PositionRadialKernel<dim>::gradient(const Point<dim>  &p,
                                      const unsigned int component) const
  {
    Tensor<1, dim> grad;
    for (unsigned int d = 0; d < dim; ++d)
      grad[d] = dxi_kernel(p, center, R0, R1, d, cylindrical);
    grad *= time_function->value(p) * translation[component];

    // Add delta_ij (gradient of mesh position, not displacement)
    grad[component] += 1.;
    return grad;
  }

  template <int dim>
  SymmetricTensor<2, dim>
  PositionRadialKernel<dim>::hessian(const Point<dim>  &p,
                                     const unsigned int component) const
  {
    SymmetricTensor<2, dim> hess;
    for (unsigned int di = 0; di < dim; ++di)
      for (unsigned int dj = di; dj < dim; ++dj)
        hess[di][dj] = d2xij_kernel(p, center, R0, R1, di, dj, cylindrical);
    hess *= time_function->value(p) * translation[component];
    return hess;
  }

  template class PositionRadialKernel<2>;
  template class PositionRadialKernel<3>;

  /**
   * MovingRadialKernel
   */
  template <int dim>
  double MovingRadialKernel<dim>::value(const Point<dim>  &p,
                                        const unsigned int component) const
  {
    const Point<dim> current_center =
      center + translation * time_function->value(p);
    return time_function->time_derivative(p) * translation[component] *
           kernel_fun(p, current_center, R0, R1, cylindrical);
  }

  template <int dim>
  double
  MovingRadialKernel<dim>::time_derivative(const Point<dim>  &p,
                                           const unsigned int component) const
  {
    const double f              = time_function->value(p);
    const double fdot           = time_function->time_derivative(p);
    const double fddot          = time_function->time_second_derivative(p);
    Point<dim>   current_center = center + translation * f;
    if constexpr (dim == 3)
      if (cylindrical)
        current_center[2] = p[2];
    const double phi_u  = kernel_fun(p, current_center, R0, R1, cylindrical);
    const double dphidr = dr_kernel(p, current_center, R0, R1, cylindrical);
    const double r      = (p - current_center).norm();
    if (r < 1e-14)
      return 0.;
    const Tensor<1, dim> drdx      = (p - current_center) / r;
    const Tensor<1, dim> dxdt      = -translation * fdot;
    const double         phi_u_dot = dphidr * drdx * dxdt;
    return translation[component] * (fddot * phi_u + fdot * phi_u_dot);
  }

  template <int dim>
  Tensor<1, dim>
  MovingRadialKernel<dim>::gradient(const Point<dim>  &p,
                                    const unsigned int component) const
  {
    const double f              = time_function->value(p);
    const double fdot           = time_function->time_derivative(p);
    Point<dim>   current_center = center + translation * f;
    if constexpr (dim == 3)
      if (cylindrical)
        current_center[2] = p[2];
    const double r = (p - current_center).norm();
    if (r < 1e-14)
      return Tensor<1, dim>();
    Tensor<1, dim> grad;
    for (unsigned int d = 0; d < dim; ++d)
      grad[d] = fdot * translation[component] *
                dxi_kernel(p, current_center, R0, R1, d, cylindrical);
    return grad;
  }

  template <int dim>
  SymmetricTensor<2, dim>
  MovingRadialKernel<dim>::hessian(const Point<dim>  &p,
                                   const unsigned int component) const
  {
    const double f              = time_function->value(p);
    const double fdot           = time_function->time_derivative(p);
    Point<dim>   current_center = center + translation * f;
    if constexpr (dim == 3)
      if (cylindrical)
        current_center[2] = p[2];
    const double r = (p - current_center).norm();
    if (r < 1e-14)
      return SymmetricTensor<2, dim>();
    const double dphidr  = dr_kernel(p, current_center, R0, R1, cylindrical);
    const double dphidrr = d2r_kernel(p, current_center, R0, R1, cylindrical);
    const Tensor<1, dim> xrel = p - current_center;
    const Tensor<1, dim> drdx = xrel / r;

    // Hess(r) = 1/r * (I - x^T*x/r^2)
    Tensor<2, dim> drdxx =
      (unit_symmetric_tensor<dim>() - outer_product(xrel, xrel) / (r * r)) / r;

    if constexpr (dim == 3)
      if (cylindrical)
        // If cylindrical kernel aligned with z, the hessian does not involve
        // z entries. Zero them out. Tensor is symmetric, so only need to zero
        // one non-diagonal entry.
        for (unsigned int d = 0; d < dim; ++d)
        {
          drdxx[d][2] = 0.;
          drdxx[2][d] = 0.;
        }

    SymmetricTensor<2, dim> hess;
    for (unsigned int di = 0; di < dim; ++di)
      for (unsigned int dj = di; dj < dim; ++dj)
        hess[di][dj] = dphidrr * drdx[di] * drdx[dj] + dphidr * drdxx[di][dj];
    hess *= fdot * translation[component];
    return hess;
  }

  template class MovingRadialKernel<2>;
  template class MovingRadialKernel<3>;

  /**
   * NormalRadialKernel
   */
  template <int dim>
  double NormalRadialKernel<dim>::value(const Point<dim> &p,
                                        const unsigned int /*component*/) const
  {
    const double     ft             = time_function->value(p);
    const Point<dim> current_center = center + translation * ft;
    Tensor<1, dim>   x_rel          = p - current_center;
    if constexpr (dim == 3)
      if (cylindrical)
        x_rel[2] = 0.;
    const double r = x_rel.norm();
    if (r < 1e-14)
      return 0.;
    // Can be a different kernel from u_MMS and/or x_MMS
    const double phi_p = kernel_fun(p, current_center, R0, R1, cylindrical);
    return -ft * a * translation * x_rel / r * phi_p;
  }

  template <int dim>
  Tensor<1, dim>
  NormalRadialKernel<dim>::gradient(const Point<dim> &p,
                                    const unsigned int /*component*/) const
  {
    const double     ft             = time_function->value(p);
    const Point<dim> current_center = center + translation * ft;
    Tensor<1, dim>   x_rel          = p - current_center;
    if constexpr (dim == 3)
      if (cylindrical)
        x_rel[2] = 0.;
    const double r = x_rel.norm();
    if (r < 1e-14)
      return Tensor<1, dim>();

    const double phi    = kernel_fun(p, current_center, R0, R1, cylindrical);
    const double dphidr = dr_kernel(p, current_center, R0, R1, cylindrical);

    Tensor<1, dim> t = translation;
    if constexpr (dim == 3)
      if (cylindrical)
        t[2] = 0.;

    Tensor<1, dim> grad;
    for (unsigned int d = 0; d < dim; ++d)
      grad[d] = -ft * a *
                (phi / r * t[d] + (dphidr / (r * r) - phi / (r * r * r)) *
                                    (t * x_rel) * x_rel[d]);
    return grad;
  }

  template class NormalRadialKernel<2>;
  template class NormalRadialKernel<3>;

} // namespace ManufacturedSolutions
