#ifndef COMPRESSIBLE_NS_SOLVER_H
#define COMPRESSIBLE_NS_SOLVER_H

#include <assembly/fe_values_driver.h>
#include <deal.II/fe/fe_values_extractors.h>
#include <navier_stokes_solver.h>
#include <scratch_data.h>

using namespace dealii;

/**
 * Compressible Navier-Stokes solver.
 * Solves the nonstabilized compressible Navier-Stokes equations:
 *
 * div(u) + alpha_r/(alpha_r p^* +1) (dp^*dt + u dot grad(p^*)) - beta_r/beta_r
 * T^* + 1 (dT^*dt + u dot grad(T^*)) = 0
 *
 * rho (dudt + u dot grad(u)) + grad(p^*) - div(mu(grad(u) + grad(u)^T) - 2/3 mu
 * I div(u)) - f = 0
 *
 * rho c_p (dT^*dt + u dot grad(T^*)) - dp^*dt - u dot grad(p^*) + div(k
 * grad(T^*)) - 2 mu d:d + 2/3 mu (div(u))^2 - r_s =0
 *
 * State equation for perfect gas:
 *                  rho = 1/R p_r/T_R (alpha_r p^* + 1)/(beta_r T^* + 1)
 *
 *      where beta_r = 1/T_r  and   alpha_r = 1/p_r
 *             p = p_ref + p^*   and   T = T_ref + T^*
 *
 *
 *
 */
template <int dim>
class CompressibleNSSolver : public NavierStokesSolver<dim>
{
  using ScratchData    = NavierStokesScratch::ScratchDataCompressibleNS<dim>;
  using AssemblyDriver = Assembly::FEValuesDriver<dim, ScratchData>;
  using CopyData       = typename AssemblyDriver::CopyData;
  using Assembler      = typename AssemblyDriver::Assembler;

public:
  /**
   * Constructor
   */
  CompressibleNSSolver(const ParameterReader<dim> &param);

  /**
   * Destructor
   */
  virtual ~CompressibleNSSolver() = default;

  /**
   * Create the scratch data, assemblers and assembly driver for this solver.
   */
  virtual std::unique_ptr<Assembly::DriverBase<dim>>
  create_assembly_driver() override;

  virtual void create_solver_specific_zero_constraints() override;
  virtual void create_solver_specific_nonzero_constraints() override;

  /**
   * Apply initial condition on the temperature and pressure
   */
  virtual void set_solver_specific_initial_conditions() override;

  /**
   * Apply exact temperature
   */
  virtual void set_solver_specific_exact_solution() override;

  /**
   *
   */
  virtual void create_sparsity_pattern() override;

  /**
   *
   */
  virtual void compute_solver_specific_errors() override;

protected:
  virtual std::vector<std::pair<std::string, unsigned int>>
  get_additional_variables_description() const override
  {
    std::vector<std::pair<std::string, unsigned int>> description;
    description.emplace_back("temperature", 1);
    return description;
  }

  virtual const FESystem<dim> &get_fe_system() const override { return *fe; }

  virtual bool uses_hp_capabilities() const override { return false; };

  virtual bool is_incompressible() const override { return false; }

protected:
  std::unique_ptr<FESystem<dim>> fe;

  // Non-owning pointer to base class fixed_mapping, used for clarity.
  const Mapping<dim> *mapping;

  FEValuesExtractors::Scalar temperature_extractor;
  ComponentMask              temperature_mask;

protected:
  /**
   * Source term.
   */
  class SourceTerm : public Function<dim>
  {
  public:
    SourceTerm(const double                        time,
               const ComponentOrdering            &ordering,
               const Parameters::SourceTerms<dim> &source_terms)
      : Function<dim>(ordering.n_components, time)
      , ordering(ordering)
      , source_terms(source_terms)
    {}

    virtual void set_time(const double new_time) override
    {
      FunctionTime<double>::set_time(new_time);
      source_terms.set_time(new_time);
    }

    virtual void vector_value(const Point<dim> &p,
                              Vector<double>   &values) const override
    {
      // source_terms.fluid_source is a function with dim+1 components
      for (unsigned int d = 0; d < dim; ++d)
        values[ordering.u_lower + d] = source_terms.fluid_source->value(p, d);
      values[ordering.p_lower] = source_terms.fluid_source->value(p, dim);
      values[ordering.t_lower] = source_terms.temperature_source->value(p);
    }

  protected:
    const ComponentOrdering     &ordering;
    Parameters::SourceTerms<dim> source_terms;
  };

  /**
   * Exact solution when performing a convergence study with a manufactured
   * solution.
   */
  class MMSSolution : public Function<dim>
  {
  public:
    MMSSolution(const double             time,
                const ComponentOrdering &ordering,
                const ManufacturedSolutions::ManufacturedSolution<dim> &mms)
      : Function<dim>(ordering.n_components, time)
      , n_components(ordering.n_components)
      , u_lower(ordering.u_lower)
      , p_lower(ordering.p_lower)
      , t_lower(ordering.t_lower)
      , mms(mms)
    {}

    // Update time in the mms functions
    virtual void set_time(const double new_time) override
    {
      FunctionTime<double>::set_time(new_time);
      mms.set_time(new_time);
    }

    virtual double value(const Point<dim>  &p,
                         const unsigned int component = 0) const override
    {
      Assert(component < n_components, ExcMessage("Component mismatch"));
      if (component >= u_lower && component < u_lower + dim)
        return mms.exact_velocity->value(p, component - u_lower);
      else if (component == p_lower)
        return mms.exact_pressure->value(p);
      else if (component == t_lower)
        return mms.exact_temperature->value(p);
      else
        DEAL_II_ASSERT_UNREACHABLE();
    }

    virtual void vector_value(const Point<dim> &p,
                              Vector<double>   &values) const override
    {
      Assert(values.size() == n_components, ExcMessage("Component mismatch"));
      for (unsigned int d = 0; d < dim; ++d)
        values[u_lower + d] = mms.exact_velocity->value(p, d);
      values[p_lower] = mms.exact_pressure->value(p);
      values[t_lower] = mms.exact_temperature->value(p);
    }

    virtual Tensor<1, dim>
    gradient(const Point<dim>  &p,
             const unsigned int component = 0) const override
    {
      Assert(component < n_components, ExcMessage("Component mismatch"));
      if (component >= u_lower && component < u_lower + dim)
        return mms.exact_velocity->gradient(p, component - u_lower);
      else if (component == p_lower)
        return mms.exact_pressure->gradient(p);
      else if (component == t_lower)
        return mms.exact_temperature->gradient(p);
      else
        DEAL_II_ASSERT_UNREACHABLE();
    }

  protected:
    const unsigned int n_components;
    const unsigned int u_lower;
    const unsigned int p_lower;
    const unsigned int t_lower;
    // MMS cannot be const since its internal time must be updated
    ManufacturedSolutions::ManufacturedSolution<dim> mms;
  };

  /**
   * Source term called when performing a convergence study.
   * This function calls the derivatives functions from the given
   * pre-set manufactured solution.
   */
  class MMSSourceTerm : public Function<dim>
  {
  public:
    MMSSourceTerm(
      const double                               time,
      const ComponentOrdering                   &ordering,
      const Parameters::PhysicalProperties<dim> &physical_properties,
      const ManufacturedSolutions::ManufacturedSolution<dim> &mms)
      : Function<dim>(ordering.n_components, time)
      , n_components(ordering.n_components)
      , u_lower(ordering.u_lower)
      , p_lower(ordering.p_lower)
      , t_lower(ordering.t_lower)
      , physical_properties(physical_properties)
      , mms(mms)
    {}

    // Update time in the mms functions
    virtual void set_time(const double new_time) override
    {
      FunctionTime<double>::set_time(new_time);
      mms.set_time(new_time);
    }

    /**
     * Evaluate the combined velocity-pressure source term for the
     * incompressible Navier-Stokes momentum-mass equations.
     */
    virtual void vector_value(const Point<dim> &p,
                              Vector<double>   &values) const override;

  protected:
    const unsigned int                         n_components;
    const unsigned int                         u_lower;
    const unsigned int                         p_lower;
    const unsigned int                         t_lower;
    const Parameters::PhysicalProperties<dim> &physical_properties;
    // MMS cannot be const since its internal time must be updated
    ManufacturedSolutions::ManufacturedSolution<dim> mms;
  };
};

#endif
