#ifndef PRESET_MMS_H
#define PRESET_MMS_H

#include <deal.II/base/function.h>
#include <parsed_function_symengine.h>

#include <array>

namespace ManufacturedSolutions
{
  using namespace dealii;

  /**
   * A vector-valued radial kernel of the form:
   *
   * v(x) = V * f(t) * kernel(|x - center|),
   *
   * where V is a vector and kernel(r) is given by
   *
   *  - 1                                     if r <= R0
   *  - 1 - (6. * s^5 - 15. * s^4 + 10 * s^3) if R0 <= r <= R1
   *  - 0                                     if r >= R1
   *
   * where s = (r - R0)/(R1 - R0).
   */
  template <int dim>
  class VectorRadialKernel : public MMSFunction<dim>
  {
  public:
    VectorRadialKernel(std::shared_ptr<ParsedFunctionSDBase<dim>> time_function,
                       const Point<dim>                          &center,
                       const double                               R0,
                       const double                               R1,
                       const Tensor<1, dim>                      &V,
                       const bool cylindrical = false)
      : MMSFunction<dim>(dim)
      , time_function(time_function)
      , center(center)
      , R0(R0)
      , R1(R1)
      , V(V)
      , cylindrical(cylindrical)
    {
      this->check_derivatives();
    }

  public:
    virtual void set_time(const double newtime) override
    {
      FunctionTime<double>::set_time(newtime);
      time_function->set_time(newtime);
    }
    virtual double value(const Point<dim>  &p,
                         const unsigned int component = 0) const override;
    virtual double
    time_derivative(const Point<dim>  &p,
                    const unsigned int component = 0) const override;
    virtual Tensor<1, dim>
    gradient(const Point<dim>  &p,
             const unsigned int component = 0) const override;
    virtual SymmetricTensor<2, dim>
    hessian(const Point<dim>  &p,
            const unsigned int component = 0) const override;

  private:
    std::shared_ptr<ParsedFunctionSDBase<dim>> time_function;
    const Point<dim>                           center;
    const double                               R0;
    const double                               R1;
    const Tensor<1, dim>                       V;
    const bool                                 cylindrical;
  };

  /**
   * A vector-valued radial kernel of the form:
   *
   * v(x) = V * f(t) * (1 - kernel(|x - center|)),
   *
   * where V is a vector. This is used for example to define a non-trivial
   * velocity field which is zero on a circle/cylinder/sphere, to test the
   * enforcement of no-slip boundary condition with a Lagrange multiplier.
   */
  template <int dim>
  class VectorOneMinusRadialKernel : public MMSFunction<dim>
  {
  public:
    VectorOneMinusRadialKernel(
      std::shared_ptr<ParsedFunctionSDBase<dim>> time_function,
      const Point<dim>                          &center,
      const double                               R0,
      const double                               R1,
      const Tensor<1, dim>                      &V,
      const bool                                 cylindrical = false)
      : MMSFunction<dim>(dim)
      , time_function(time_function)
      , center(center)
      , R0(R0)
      , R1(R1)
      , V(V)
      , cylindrical(cylindrical)
    {
      this->check_derivatives();
    }

  public:
    virtual void set_time(const double newtime) override
    {
      FunctionTime<double>::set_time(newtime);
      time_function->set_time(newtime);
    }
    virtual double value(const Point<dim>  &p,
                         const unsigned int component = 0) const override;
    virtual double
    time_derivative(const Point<dim>  &p,
                    const unsigned int component = 0) const override;
    virtual Tensor<1, dim>
    gradient(const Point<dim>  &p,
             const unsigned int component = 0) const override;
    virtual SymmetricTensor<2, dim>
    hessian(const Point<dim>  &p,
            const unsigned int component = 0) const override;

  private:
    std::shared_ptr<ParsedFunctionSDBase<dim>> time_function;
    const Point<dim>                           center;
    const double                               R0;
    const double                               R1;
    const Tensor<1, dim>                       V;
    const bool                                 cylindrical;
  };

  /**
   * A vector-valued field of the form:
   *
   * u(x, t) = W(t) * B(sigma(x)), with B(sigma) = 1 - (1 - sigma)_+^6
   *
   * and sigma = (|x - center|^2 - R0^2) / (R1^2 - R0^2), where W(t) is a
   * vector-valued function of time and (.)_+ := max(., 0). B vanishes on the
   * sphere (circle in 2D) of radius R0, with a nonzero normal derivative, and
   * B = 1 outside the sphere of radius R1, where u = W(t) is uniform. B is a
   * polynomial for |x - center| < R1 and is C^5 across |x - center| = R1.
   *
   * This is the relative velocity u_r = u - V of a manufactured solution for
   * the body-frame solver (NSSolverBodyFrame), with a body of radius R0 and
   * W = U_inf - V(t): it vanishes on the body, with a nonzero viscous traction,
   * and is uniform with zero gradient on the far-field and outflow boundaries
   * beyond R1. It is not divergence-free, which the source term of the mass
   * equation compensates.
   *
   * If cylindrical = true (3D only), |x - center| is the distance to the
   * z-aligned axis through the center.
   */
  template <int dim>
  class BodyFrameRadialKernel : public MMSFunction<dim>
  {
  public:
    BodyFrameRadialKernel(
      std::shared_ptr<ParsedFunctionSDBase<dim>> time_function,
      const Point<dim>                          &center,
      const double                               R0,
      const double                               R1,
      const bool                                 cylindrical = false);

  public:
    virtual void set_time(const double newtime) override
    {
      FunctionTime<double>::set_time(newtime);
      time_function->set_time(newtime);
    }
    virtual double value(const Point<dim>  &p,
                         const unsigned int component = 0) const override;
    virtual double
    time_derivative(const Point<dim>  &p,
                    const unsigned int component = 0) const override;
    virtual double
    time_second_derivative(const Point<dim>  &p,
                           const unsigned int component = 0) const override;
    virtual double
    time_third_derivative(const Point<dim>  &p,
                          const unsigned int component = 0) const override;
    virtual Tensor<1, dim>
    gradient(const Point<dim>  &p,
             const unsigned int component = 0) const override;
    virtual SymmetricTensor<2, dim>
    hessian(const Point<dim>  &p,
            const unsigned int component = 0) const override;

  private:
    /**
     * Vector from the center (from the axis if cylindrical) to @p p.
     */
    Tensor<1, dim> radial_vector(const Point<dim> &p) const;

    /**
     * B(sigma(p)) and its first and second derivatives with respect to sigma.
     */
    std::array<double, 3> profile(const Point<dim> &p) const;

  private:
    // W(t), with dim components
    std::shared_ptr<ParsedFunctionSDBase<dim>> time_function;
    const Point<dim>                           center;
    const double                               R0;
    const double                               R1;
    const bool                                 cylindrical;
  };

  /**
   * x_MMS(X, t) = X_0 + f(t) * kernel(|X - center|) * translation,
   *
   * where kernel is a C^2 bell-shaped function
   * and translation is the final translation vector.
   */
  template <int dim>
  class PositionRadialKernel : public MMSFunction<dim>
  {
  public:
    PositionRadialKernel(
      std::shared_ptr<ParsedFunctionSDBase<dim>> time_function,
      const Point<dim>                          &center,
      const double                               R0,
      const double                               R1,
      const Tensor<1, dim>                      &translation,
      const bool                                 cylindrical = false)
      : MMSFunction<dim>(dim)
      , time_function(time_function)
      , center(center)
      , R0(R0)
      , R1(R1)
      , translation(translation)
      , cylindrical(cylindrical)
    {
      this->check_derivatives();
    }

  public:
    virtual void set_time(const double newtime) override
    {
      FunctionTime<double>::set_time(newtime);
      time_function->set_time(newtime);
    }
    virtual double value(const Point<dim>  &p,
                         const unsigned int component = 0) const override;
    virtual double
    time_derivative(const Point<dim>  &p,
                    const unsigned int component = 0) const override;
    virtual Tensor<1, dim>
    gradient(const Point<dim>  &p,
             const unsigned int component = 0) const override;
    virtual SymmetricTensor<2, dim>
    hessian(const Point<dim>  &p,
            const unsigned int component = 0) const override;

  private:
    std::shared_ptr<ParsedFunctionSDBase<dim>> time_function;
    const Point<dim>                           center;
    const double                               R0;
    const double                               R1;
    const Tensor<1, dim>                       translation;
    const bool                                 cylindrical;
  };

  /**
   * Identical to above, but here the centers moves according to
   *  c(t) = c0 + translation * f(t)
   */
  template <int dim>
  class MovingRadialKernel : public MMSFunction<dim>
  {
  public:
    MovingRadialKernel(std::shared_ptr<ParsedFunctionSDBase<dim>> time_function,
                       const Point<dim>                          &center,
                       const double                               R0,
                       const double                               R1,
                       const Tensor<1, dim>                      &translation,
                       const bool cylindrical = false)
      : MMSFunction<dim>(dim)
      , time_function(time_function)
      , center(center)
      , R0(R0)
      , R1(R1)
      , translation(translation)
      , cylindrical(cylindrical)
    {
      this->check_derivatives();
    }

  public:
    virtual void set_time(const double newtime) override
    {
      FunctionTime<double>::set_time(newtime);
      time_function->set_time(newtime);
    }
    virtual double value(const Point<dim>  &p,
                         const unsigned int component = 0) const override;
    virtual double
    time_derivative(const Point<dim>  &p,
                    const unsigned int component = 0) const override;
    virtual Tensor<1, dim>
    gradient(const Point<dim>  &p,
             const unsigned int component = 0) const override;
    virtual SymmetricTensor<2, dim>
    hessian(const Point<dim>  &p,
            const unsigned int component = 0) const override;

  private:
    std::shared_ptr<ParsedFunctionSDBase<dim>> time_function;
    const Point<dim>                           center;
    const double                               R0;
    const double                               R1;
    const Tensor<1, dim>                       translation;
    const bool                                 cylindrical;
  };

  /**
   * A scalar field with prescribed dot product with normal :
   *
   * g(x,t) = f(t) * (a*dir cdot (x - x_0(t))/||x - x_0(t)||) * kernel(r(x,t)),
   *
   * where a is a scalar, dir is a (non necessarily unit) translation vector and
   * x0(t) = c_0 + dir*f(t) is the current location of the center of the kernel.
   * Denoting n := (x - x_0(t))/||x - x_0(t)||) the unit vector along x-x_0,
   * this also writes:
   *
   *        = f(t) * (a*dir cdot n) * kernel(r(x,t))
   *
   * This function is used to build a manufacture pressure for the FSI solver.
   *
   * Note: neither the time derivative or Hessian matrix are implemented for
   * this function.
   */
  template <int dim>
  class NormalRadialKernel : public MMSFunction<dim>
  {
  public:
    NormalRadialKernel(std::shared_ptr<ParsedFunctionSDBase<dim>> time_function,
                       const Point<dim>                          &center,
                       const double                               R0,
                       const double                               R1,
                       const Tensor<1, dim>                      &translation,
                       const double                               a,
                       const bool cylindrical = false)
      : MMSFunction<dim>(dim,
                         /*ignore_time_derivative =*/true,
                         /*ignore_hessian =*/true)
      , time_function(time_function)
      , center(center)
      , R0(R0)
      , R1(R1)
      , translation(translation)
      , a(a)
      , cylindrical(cylindrical)
    {
      this->check_derivatives();
    }

  public:
    virtual void set_time(const double newtime) override
    {
      FunctionTime<double>::set_time(newtime);
      time_function->set_time(newtime);
    }
    virtual double value(const Point<dim>  &p,
                         const unsigned int component = 0) const override;
    virtual double
    time_derivative(const Point<dim> & /*p*/,
                    const unsigned int /*component*/ = 0) const override
    {
      Assert(!this->ignore_time_derivative, TimeDerivativeIsIgnored());
      return 0.;
    }
    virtual Tensor<1, dim>
    gradient(const Point<dim>  &p,
             const unsigned int component = 0) const override;
    virtual SymmetricTensor<2, dim>
    hessian(const Point<dim> & /*p*/,
            const unsigned int /*component*/ = 0) const override
    {
      Assert(!this->ignore_hessian, HessianIsIgnored());
      return SymmetricTensor<2, dim>();
    }

  private:
    std::shared_ptr<ParsedFunctionSDBase<dim>> time_function;
    const Point<dim>                           center;
    const double                               R0;
    const double                               R1;
    const Tensor<1, dim>                       translation;
    const double                               a;
    const bool                                 cylindrical;
  };

  /**
   * A spatially constant vector field which only depends on time.
   * FIXME: Not very useful, can be easily done with simple function parsers.
   */
  template <int dim>
  class TimeDependentVector : public MMSFunction<dim>
  {
  public:
    TimeDependentVector(
      std::shared_ptr<ParsedFunctionSDBase<dim>> time_function,
      const Tensor<1, dim>                      &constant_vector)
      : MMSFunction<dim>(dim)
      , time_function(time_function)
      , constant_vector(constant_vector)
    {
      this->check_derivatives();
    }

  public:
  public:
    virtual void set_time(const double newtime) override
    {
      FunctionTime<double>::set_time(newtime);
      time_function->set_time(newtime);
    }
    virtual double value(const Point<dim>  &p,
                         const unsigned int component = 0) const override
    {
      return constant_vector[component] * time_function->value(p);
    }
    virtual double
    time_derivative(const Point<dim>  &p,
                    const unsigned int component = 0) const override
    {
      return constant_vector[component] * time_function->time_derivative(p);
    }
    virtual Tensor<1, dim>
    gradient(const Point<dim> & /*p*/,
             const unsigned int /*component*/ = 0) const override
    {
      return Tensor<1, dim>();
    }
    virtual SymmetricTensor<2, dim>
    hessian(const Point<dim> & /*p*/,
            const unsigned int /*component*/ = 0) const override
    {
      return SymmetricTensor<2, dim>();
    }

  private:
    std::shared_ptr<ParsedFunctionSDBase<dim>> time_function;
    const Tensor<1, dim>                       constant_vector;
  };


} // namespace ManufacturedSolutions

#endif
