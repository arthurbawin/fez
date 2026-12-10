#ifndef PARAMETERS_H
#define PARAMETERS_H

#include <deal.II/base/exceptions.h>
#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/parsed_function.h>
#include <deal.II/numerics/vector_tools_common.h>
#include <parsed_function_symengine.h>
#include <solver_info.h>

// Forward declaration
namespace PostProcessingTools
{
  enum class PostprocessorAtDofTypes;
}

#define DECLARE_VERBOSITY_PARAM(prm, default_verbosity)                        \
  (prm).declare_entry("verbosity",                                             \
                      std::string(default_verbosity),                          \
                      Patterns::Selection("quiet|verbose"),                    \
                      "Level of message display in console: quiet or verbose " \
                      "(default: " +                                           \
                        std::string(default_verbosity) + ")");

#define READ_VERBOSITY_PARAM(prm, verbosity)                     \
  {                                                              \
    const std::string parsed_verbosity = (prm).get("verbosity"); \
    if (parsed_verbosity == "quiet")                             \
      verbosity = Verbosity::quiet;                              \
    if (parsed_verbosity == "verbose")                           \
      verbosity = Verbosity::verbose;                            \
  }

/**
 * This namespace contains the parameters used to control the various
 * parts of the solvers : mesh, (non-)linear solver, time integration, etc.
 */
namespace Parameters
{
  using namespace dealii;

  /**
   * Verbosity is set to "verbose" by default for all structures.
   */
  enum class Verbosity
  {
    quiet,
    verbose
  };

  // The problem dimension is read in a first pass to instantiate the right
  // pre-compiled solver. Because dimension in deal.II is not a simulation
  // parameters per se, this is not done here, but in utilities.h. However, the
  // "Dimension" block read by the function in utilities.h should still be read
  // in the real run to avoid an exception. This is done here, and the dimension
  // is not parsed.
  struct DummyDimension
  {
    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  struct Timer
  {
    bool enable_timer;

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  struct BoundaryConditionsData
  {
    Verbosity fluid_verbosity;

    // These are parsed in utilities.h
    unsigned int n_fluid_bc         = 0;
    unsigned int n_pseudosolid_bc   = 0;
    unsigned int n_cahn_hilliard_bc = 0;
    unsigned int n_heat_bc          = 0;

    // FIXME: This is not BC related, maybe move this in a dedicated entity
    unsigned int n_metric_fields = 0;

    bool fix_pressure_constant;
    bool enforce_zero_mean_pressure;
    // Point closest to the pressure DoF pinned by fix_pressure_constant.
    std::vector<double> pressure_reference_point;

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  struct Mesh
  {
    Verbosity verbosity;

    // Gmsh mesh file
    std::string filename;

    bool         use_deal_ii_cube_mesh;
    std::string  deal_ii_preset_mesh;
    std::string  deal_ii_mesh_param;
    unsigned int refinement_level;

    // Name of each mesh physical entities
    std::map<types::boundary_id, std::string> id2name;
    std::map<std::string, types::boundary_id> name2id;

    /**
     * Parameters controlling the mesh adaptation procedure
     */
    struct Adaptation
    {
      Verbosity verbosity;

      bool enable;

      // Directory into which mesh adaptation-related files are written
      std::string adapt_dir;

      // Extension for the adapted meshes
      std::string adapted_mesh_extension;

      /**
       * Available mesh adaptation strategies:
       * - adaptation with a Riemannian metric, originating from one or more FE
       * fields. For simplicial meshes only, as anisotropic metric-based meshing
       * libraries exist only for simplicial meshes for now.
       * - (not yet implemented:) hierarchical adaptation, using deal.II's
       * routines and p4est. For quad/hex meshes only.
       */
      enum class Strategy
      {
        RiemannianMetric,
        LocalRefinement
      } strategy;

      bool with_metric_based_adaptation() const
      {
        return enable && strategy == Strategy::RiemannianMetric;
      }

      bool with_tree_based_adaptation() const
      {
        return enable && strategy == Strategy::LocalRefinement;
      }

      /**
       * Parameters for mesh adaptation with a Riemannian metric
       */
      struct Metric
      {
        /**
         * Number of fixed point iterations to perform, to converge the
         * mesh-solution pair. For steady simulations, this is the number of
         * times the solver is run, and the mesh is adapted this number of
         * times minus one. For unsteady simulations, this is the number of
         * times the whole simulation is run, and the meshes are adapted on
         * sub-intervals, this number of times minus one.
         */
        unsigned int n_fixed_point;

        unsigned int current_fixed_point_iteration = 0;

        // Level of verbosity of the MMG library
        unsigned int mmg_verbosity;

        // For steady simulations, specify whether the solution should be
        // transferred (projected) from the initial mesh to the adapted mesh.
        bool transfer_solution;

        unsigned int n_time_intervals;

        bool is_last_fixed_point_iteration() const
        {
          return current_fixed_point_iteration == n_fixed_point - 1;
        }

        /**
         * Metric-based mesh adaptation is typically performed within a fixed
         * point loop, converging the mesh-solution pair together.
         * These parameters specify how to update the prescribed simulation
         * parameters in between fixed-point iterations. This allows, for
         * instance, reducing the interface thickness of a CHNS simulation as
         * the mesh is refined.
         */
        struct FixedPointUpdates
        {
          Verbosity verbosity;

          /**
           * Base struct for quantities updated during fixed point loop.
           */
          struct UpdateBase
          {
            // Enable/disable this update
            bool enable;

            // Quantity will be updated according to this frequency
            unsigned int update_frequency;

            // When updated, quantity will be multiplied by this value
            double factor;

            // If the quantity must be replaced in function objects, this is
            // the string that will be replaced.
            std::string constant_name;
          };

          // This struct controls the update of the interface thickness in a
          // Cahn-Hilliard Navier-Stokes simulation.
          struct CHNSInterfaceThickness : public UpdateBase
          {
          } chns_interface_thickness;
        } fixed_point_updates;
      } metric;

      /**
       * Parameters for mesh adaptation using deal.II's facilities, using p4est
       * tree-based meshes.
       */
      struct TreeAMR
      {
        enum class RefinementStrategy
        {
          FixedNumber,
          FixedFraction,
          // Graded band around the CHNS interface: each cell targets a level
          // given by the distance to the interface reconstructed from phi.
          InterfaceBand,
          // Kelly fixed-number marking, with the band as a minimum level
          // (interface band with "combine with kelly").
          InterfaceBandKelly
        } refinement_strategy;

        // Interface band: increasing thresholds on |phi|. Cells closer to the
        // interface than the iso |phi| = thresholds[k] (plus the margin)
        // target the level max_level - k, the other cells min_level.
        std::vector<double> interface_band_thresholds;

        // Interface band: extra distance, in units of the interface thickness,
        // added to each threshold to anticipate the interface motion.
        double interface_band_margin;

        // Variables driving mesh refinement/coarsening
        std::vector<SolverInfo::VariableType> variables_for_adaptation;

        // The target fractions of cells or cellwise errors to refine and
        // coarsen, depending on the refinement strategy.
        double fraction_to_refine;
        double fraction_to_coarsen;

        // Maximum number of cells allowed
        unsigned int max_n_cells;

        // Minimum and maximum grid levels allowed
        unsigned int min_level;
        unsigned int max_level;

        // For steady-state computations, the number of times the mesh is
        // adapted to the solution. One extra solve is performed, to obtain the
        // solution on the last adapted mesh (i.e., setting this value to 1
        // yields 2 resolutions).
        unsigned int n_steady_adaptation_steps;

        // For unsteady computations, the number of refinement steps to adapt
        // the mesh to the initial condition.
        unsigned int n_prerefinement_steps;

        // Frequency (in time steps) at which the mesh is adapted
        unsigned int adapt_frequency;

      } tree_amr;
    } adaptation;

    void declare_parameters(ParameterHandler &prm, const int dim);
    void read_parameters(ParameterHandler &prm);
  };

  struct Output
  {
    bool         write_results;
    std::string  output_dir;
    std::string  output_prefix;
    unsigned int vtu_output_frequency;

    // Number of VTU files when writing in parallel
    unsigned int n_vtu_groups;

    // Number of cells subdivisions for visualization
    unsigned int n_subdivisions;

    // Output data when using a (steady or unsteady) fixed-point method,
    // typically when using a riemannian metric to adapt the mesh.
    struct FixedPointMethod
    {
      // Specifies whether a single pvd must be generated.
      // If true, only a pvd file for the last fixed-point iteration is written.
      // If false, one pvd file is generated per fixed-point iteration.
      bool single_pvd;

      // This flag is used only for the unsteady fixed-point method.
      // If true, then at the junction time between two time sub-intervals, the
      // solution on both the current and the next mesh are written in the pvd
      // file, which effectively duplicates these timesteps. If false, only the
      // solution after transfer on the next mesh will appear.
      //
      // In other words, the outputted solutions are for the times [t_i, t_i+1]
      // if true, and for times [t_i, t_i+1) if false, except for the last
      // interval, which always includes the final time.
      bool show_solution_transfer;
    } fixed_point;

    // A "skin" is a codimension 1 boundary on which we wish to extract data
    // for visualization and/or postprocessing
    struct Skin
    {
      bool               write_results;
      types::boundary_id boundary_id;
      std::string        output_prefix;
      unsigned int       output_frequency;
    } skin;

    static void declare_parameters(ParameterHandler &prm);
    void        read_parameters(ParameterHandler &prm);
  };

  struct PostProcessing
  {
    // A small base struct for features common to all postprocessings.
    struct PostProcessingBase
    {
      Verbosity verbosity;

      // Enable/disable this postprocessing
      bool enable;

      // Output options
      unsigned int output_frequency;
    };

    // A small base struct for postprocessed quantities which are written to a
    // file.
    struct PostProcessingFile : public PostProcessingBase
    {
      // Output the results of this postprocessing to a file
      bool write_results;

      // Name of the file without the extension
      std::string output_prefix;

      // Number of significant digits to write
      unsigned int precision;
    };

    // Derived class for postprocessing on one or more boundaries
    struct PostProcessingFileBoundary : public PostProcessingFile
    {
      std::vector<types::boundary_id> boundary_ids;
    };

    /**
     * Compute the volume integrals of finite element variables.
     * Vector-valued variables are integrated component-wise.
     */
    struct FieldIntegral : public PostProcessingFile
    {
      std::vector<SolverInfo::VariableType> variables;
    } field_integral;

    // Hydrodynamic forces on one or more boundaries
    struct Forces : public PostProcessingFileBoundary
    {
      // The method used to evaluate the forces on a boundary
      enum class ComputationMethod
      {
        stress_vector,
        lagrange_multiplier
      } method;
    } forces;

    // For the FSI solver, compute and export the position of the structure's
    // geometric center.
    struct StructurePosition : public PostProcessingFileBoundary
    {
      // No additional members for now
    } structure_position;

    // Cut structure into slices and compute forces on each individual slice
    // Used e.g. to measure correlation of forces coefficients along cylinder
    struct Slices : public PostProcessingFileBoundary
    {
      std::string  along_which_axis;
      unsigned int n_slices;
      bool         compute_forces_on_slices;
    } slices;

    // For the CHNS solver, compute the volume of each phase
    struct CHNSPhasesVolume : public PostProcessingFile
    {
    } chns_volumes;

    // For the CHNS solver, compute the center of mass of each phase
    struct CHNSPhasesCenterOfMass : public PostProcessingFile
    {
    } chns_center_mass;

    // For the CHNS solver, compute the average velocity in each phase
    struct CHNSPhasesAvgVelocity : public PostProcessingFile
    {
    } chns_avg_velocity;

    // Quasi-incompressible CHNS: mass and phase integrals, and their changes
    // from the first monitored state.
    struct CHNSConservation : public PostProcessingFile
    {
    } chns_conservation;

    // Quasi-incompressible CHNS: energy components, physical dissipations and
    // the residual of the discrete energy identity.
    struct CHNSEnergy : public PostProcessingFile
    {
    } chns_energy;

    // Quasi-incompressible CHNS: energy components integrated separately over
    // phi >= 0 and phi < 0.
    struct CHNSPhaseEnergy : public PostProcessingFile
    {
    } chns_phase_energy;

    /**
     * A base struct for postprocessing tools which produce a field, which is
     * typically written to the visualization file alongside the solution (e.g.,
     * vorticity, Q-criterion, mesh velocity, ...).
     *
     * This field can either be defined with a DataPostprocessor (outputted at
     * visualization nodes directly), or with a PostprocessorAtDofBase, in which
     * case the field is described as the degrees of freedom of some finite
     * element approximation (e.g., an L2 projection).
     */
    struct PostProcessingField : public PostProcessingBase
    {
      /**
       * Available computation methods to compute the field.
       * Not all methods are implemented for all derived PostProcessingField.
       */
      enum class ComputationMethod
      {
        /**
         * Use a class derived from DataPostprocessor to evaluate this field.
         * The term "discontinuous" is kind of a misnomer, as it is really only
         * discontinuous if we are postprocessing derivatives of a finite
         * element approximation (i.e., postprocessing the values of a
         * continuous field will still yield a continuous field).
         */
        discontinuous,

        /**
         * Compute an L2 projection of the original (usually discontinuous)
         * field. The resulting field is continuous is using a CG approximation
         * to represent the projection.
         */
        l2_projection,

        /**
         * Compute a weighted average of the original field. See the individual
         * implementations for more information about the weights.
         */
        weighted_average
      } method;

      // If using a dof-based representation of the postprocessed field, the
      // degree of the associated finite element approximation.
      unsigned int degree;
    };

    // Vorticity field. As in deal.II, the result is a "curl_type", so a scalar
    // field in 2D and a vector-valued field in 3D.
    struct Vorticity : public PostProcessingField
    {
    } vorticity;

    // Q-criterion scalar field (second invariant of the velocity gradient).
    struct QCriterion : public PostProcessingField
    {
    } q_criterion;

    // Mesh velocity.
    struct MeshVelocity : public PostProcessingField
    {
    } mesh_velocity;

    /**
     * All the PostProcessingField.
     */
    std::map<PostProcessingTools::PostprocessorAtDofTypes,
             PostProcessingField *>
      field_postprocessors;

    static void declare_parameters(ParameterHandler &prm);
    void        read_parameters(ParameterHandler &prm);
  };

  template <int dim>
  struct FiniteElements
  {
    // If true, use hypercubes, otherwise use simplices (default).
    bool use_quads;

    // Degree of the velocity interpolation
    unsigned int velocity_degree;

    // Degree of the pressure interpolation
    unsigned int pressure_degree;

    // Degree of the mesh position interpolation
    unsigned int mesh_position_degree;

    // Degree of the Lagrange multipliers interpolation
    // when enforcing weak no-slip constraints
    unsigned int no_slip_lagrange_mult_degree;

    // Degree of the tracer and potential interpolation for two-phase
    // flows with a Cahn-Hilliard Navier-Stokes model
    unsigned int tracer_degree;
    unsigned int potential_degree;

    // Degree of the temperature for the heat equation and energy equation
    unsigned int temperature_degree;

    unsigned int
    get_variable_degree(const SolverInfo::VariableType variable) const
    {
      using V = SolverInfo::VariableType;
      switch (variable)
      {
        case V::velocity:
          return velocity_degree;
        case V::pressure:
          return pressure_degree;
        case V::mesh_position:
          return mesh_position_degree;
        case V::temperature:
          return temperature_degree;
        case V::phase_tracer:
          return tracer_degree;
        case V::phase_potential:
          return potential_degree;
        case V::lagrange_mult:
          return no_slip_lagrange_mult_degree;
        default:
          DEAL_II_ASSERT_UNREACHABLE();
      }
    }

    // Degree of the reference-to-physical mapping(s)
    unsigned int mapping_degree;

    struct QuadratureRule
    {
      enum class Type
      {
        GaussSimplex,
        WitherdenVincent
      } type;

      unsigned int n_pts_1D_simplex_cell_quad;
      unsigned int n_pts_1D_simplex_face_quad;
    };

    QuadratureRule rule;
    QuadratureRule rule_for_error;

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  struct Fluid
  {
    // If using the incompressible Navier-Stokes solver, this is the constant
    // fluid density. If using the compressible Navier-Stokes solver, this is
    // the reference density.
    double density;

    // Kinematic viscosity
    double kinematic_viscosity;

    // Dynamic viscosity
    double dynamic_viscosity;

    // Thermal conductivity
    double thermal_conductivity;

    // Heat capacity at constant pressure c_p
    double heat_capacity_at_constant_pressure;

    // Gas constant for this specific gas (R^*, and not R)
    double gas_constant;

    // Reference pressure and temperature represent the conditions around which
    // the equations are linearized in the compressible solver, and are used to
    // compute the alpha_r and beta_r coefficients. p = p_ref + p^*   and   T =
    // T_ref + T^*
    double pressure_ref;
    double temperature_ref;

    void declare_parameters(ParameterHandler &prm, unsigned int index);
    void read_parameters(ParameterHandler &prm, unsigned int index);
  };

  template <int dim>
  class PseudoSolid
  {
  public:
    enum class ConstitutiveModel
    {
      linear_elasticity,
      neo_hookean,
      ogden
    } constitutive_model;

    std::shared_ptr<ManufacturedSolutions::ParsedFunctionSDBase<dim>>
      lame_lambda_fun;
    std::shared_ptr<ManufacturedSolutions::ParsedFunctionSDBase<dim>>
      lame_mu_fun;

    // For an Ogden hyperleastic solid, the value of the parameter beta.
    double ogden_beta;

  public:
    void set_time(const double newtime)
    {
      lame_lambda_fun->set_time(newtime);
      lame_mu_fun->set_time(newtime);
    }
    void declare_parameters(ParameterHandler &prm, unsigned int index);
    void read_parameters(ParameterHandler &prm, unsigned int index);
  };

  template <int dim>
  class PhysicalProperties
  {
  public:
    const unsigned int max_fluids = 2;
    unsigned int       n_fluids;
    std::vector<Fluid> fluids;

    const unsigned int            max_pseudosolids = 1;
    unsigned int                  n_pseudosolids;
    std::vector<PseudoSolid<dim>> pseudosolids;

    /**
     * Body force vector (e.g., gravitational acceleration). In solvers where
     * the momentum equation is divided by density (incompressible single-fluid
     * NS), this is used directly as a kinematic acceleration. In solvers with
     * variable density (CHNS, compressible NS), it is multiplied by the local
     * density to obtain the volumetric force term.
     */
    Tensor<1, dim> body_force;

  public:
    void set_time(const double newtime)
    {
      for (auto &ps : pseudosolids)
        ps.set_time(newtime);
    }
    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  struct NonLinearSolver
  {
    Verbosity verbosity;

    double       tolerance;
    double       divergence_tolerance;
    unsigned int max_iterations;
    bool         analytic_jacobian;

    struct LineSearch
    {
      bool enable;

      // Max number of trial steps, including the full step alpha = 1
      unsigned int max_backtrack_steps;

      // Number of accepted residuals in the nonmonotone line-search window
      unsigned int memory;
    } line_search;

    struct MatrixReassembly
    {
      // Reassemble the matrix if the residual norm decreased by less than this
      // factor during the last Newton step, in [0, 1)
      double decrease_tolerance;

      // Reuse the matrix of the previous time step at the first Newton
      // iteration of a time step (see heuristic in newton_solver.h)
      bool reuse_across_time_steps;

      // Maximum number of time steps solved with the same matrix when reusing
      // it across time steps (0: no limit)
      unsigned int max_time_steps;
    } matrix_reassembly;

    // Options to compare the Jacobian matrix with its finite differences
    // approximation.
    bool   compare_jacobian_with_finite_differences;
    double analytical_jacobian_absolute_tolerance;
    double analytical_jacobian_relative_tolerance;
    bool   write_problematic_elements;

    /**
     * Finite differences scheme used to approximate the Jacobian matrix.
     */
    enum class FiniteDifferenceScheme
    {
      /**
       * First-order forward differences, with a step
       * h = eps^(1/2) max(1, |u_j|) for dof j, balancing the truncation
       * (O(h)) and round-off (about 2 eps |R| / h) errors, for an error of
       * about eps^(1/2) |R|.
       */
      forward,

      /**
       * Second-order centered differences, with a step
       * h = eps^(1/3) max(1, |u_j|) for dof j, balancing the truncation
       * (O(h^2)) and round-off errors, for an error of about eps^(2/3) |R|.
       * This needs twice as many residual evaluations.
       */
      centered
    } finite_difference_scheme;

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  struct LinearSolver
  {
    Verbosity verbosity;

    enum class Method
    {
      direct_mumps,
      cg,
      gmres
    } method;

    enum class PreconditionerType
    {
      none,
      ilu,
      block_jacobi,
      amg
    } preconditioner;

    // Absolute and relative tolerances and max number of iterations for
    // iterative solvers. The solver stops when the residual norm is below
    // max(absolute_tolerance, relative_tolerance * initial residual norm).
    double       absolute_tolerance;
    double       relative_tolerance;
    unsigned int max_iterations;

    // Number of Krylov vectors stored before restarting GMRES
    unsigned int max_krylov_vectors;

    // Use right preconditioning for GMRES (left if false)
    bool right_preconditioning;

    // Fill-in levels for ILU preconditioner
    unsigned int ilu_fill_level;

    /**
     * When using MUMPS as solver, "reuse" the symbolic factorization of the
     * system matrix across the solves. If the sparsity pattern does not change,
     * then the symbolic factorization can be conserved, saving time.
     *
     * This is done through an extension of deal.II's PETSc interface to MUMPS,
     * which, as a beneficial side effect, also checks the MUMPS error code,
     * which is not done in deal.II. This allows throwing an error when the
     * matrix is singular, instead of getting "nan" results.
     *
     * TODO: the associated MUMPS solver should be looked into, as it is
     * unclear that the factorization is indeed reused and/or that it is more
     * efficient. Unlike Pardiso, the symbolic factorization step is not cleanly
     * separated from the actual factorization and solve steps.
     */
    bool reuse;

    void declare_parameters(ParameterHandler  &prm,
                            const std::string &solver_type);
    void read_parameters(ParameterHandler &prm, const std::string &solver_type);
  };

  struct TimeIntegration
  {
    Verbosity verbosity;

    double dt;
    double t_initial;
    double t_end;

    enum class Scheme
    {
      stationary,
      BDF1,
      BDF2
    } scheme;

    enum class BDFStart
    {
      BDF1,
      initial_condition
    } bdfstart;

    // For BDF2 scheme using BDF1 a starting scheme, the BDF1 step is
    // done with this value times the initial time step.
    double bdf_starting_step_ratio;

    // Degree of the polynomial extrapolation of the previous solutions used
    // as initial guess for the nonlinear solver (0: previous solution), at
    // most the order of the BDF scheme minus 1.
    unsigned int initial_guess_extrapolation_degree;

    struct Adaptation
    {
      Verbosity verbosity;

      bool enable;

      // Implemented strategies for time step adaptation:
      // - adapt based on an estimate of the BDF truncation error
      // - adapt based on the maximum CFL number (only for solvers with
      //   a velocity variable)
      enum class AdaptationStrategy
      {
        BDFTruncationError,
        CFL
      } strategy;

      // Bounds on the time step, applied in this order (see clamp_timestep()):
      // the ratio between the next and current time steps is bounded to
      // [max_timestep_reduction, max_timestep_increase] (and by 1 + sqrt(2) for
      // BDF2, the zero-stability limit of the variable-step method), then the
      // time step itself to [min_timestep, max_timestep].
      double max_timestep;
      double min_timestep;
      double max_timestep_increase;
      double max_timestep_reduction;

      // The step size ratio proposed by the strategy is multiplied by this
      // factor (in (0, 1]), so that the next step aims below the target.
      double safety_factor;

      // Threshold on increases: an increase is applied only if the ratio
      // between the next and current time steps is at least
      // min_timestep_increase, and after at least min_steps_between_increases
      // steps since the last change. Otherwise the time step is kept. Each
      // change usually requires a new matrix assembly and factorization.
      double       min_timestep_increase;
      unsigned int min_steps_between_increases;

      // Required times : the simulation must absolutely go through these
      // FIXME: Currently unused, because it is tricky to adjust or merge the
      // time steps to reach the required times without considering corner
      // cases.
      std::vector<double> required_times;

      // Parameters for adaptation based on the BDF truncation error
      struct BDFTruncationError
      {
        // With the max norm, the error of each variable is the maximum of the
        // estimate over its dofs, compared with target_error for this variable.
        // With the weighted RMS norm, the error is the rms over the dofs of the
        // variables in error_variables of e_i / (atol + rtol |u_i|), compared
        // with 1.
        enum class ErrorNorm
        {
          max,
          weighted_rms
        } error_norm;

        // For error_norm = max: target error of each variable. The next time
        // step is the one for which the most critical variable reaches its
        // target, with the error behaving as dt^(p+1) for BDF order p. This
        // error is halved at each step of a time convergence study.
        std::map<SolverInfo::VariableType, double> target_error;

        // For error_norm = weighted_rms: relative and absolute tolerances
        // (absolute > 0), and variables included in the norm (all variables of
        // the solver if empty). The tolerances are halved at each step of a
        // time convergence study.
        double                                relative_tolerance;
        double                                absolute_tolerance;
        std::vector<SolverInfo::VariableType> error_variables;

        // Reject a time step whose error ratio (error / target_error of a
        // variable for the max norm, the weighted RMS error for the weighted
        // RMS norm) exceeds reject_error_factor (> 1). The step is then
        // retried from the previous solution with a smaller time step, based
        // on this error. The simulation stops after 5 consecutive rejections.
        bool   reject_timestep_with_large_error;
        double reject_error_factor;

        // FIXME: Currently unused, because we may or may not want to compute
        // the convergence of the error estimator w.r.t. the true error.
        bool compute_error_on_estimator;
      } bdf_error;

      // Parameters for adaptation based on CFL: the next time step is the one
      // for which the maximum CFL number reaches target_cfl. A step is rejected
      // if its max CFL number exceeds reject_cfl_factor times target_cfl (if
      // reject_timestep_with_large_cfl), and retried with a smaller time step.
      struct CFL
      {
        double target_cfl;
        bool   reject_timestep_with_large_cfl;
        double reject_cfl_factor;
      } cfl;
    } adaptation;

    /**
     * If using the transient fixed point mesh adaptation method, this is the
     * number of subintervals into which the overall simulation interval is
     * split.
     */
    unsigned int n_time_intervals;
    unsigned int n_steady_adaptation_steps;

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
    bool is_steady() const { return scheme == Scheme::stationary; }

    // Order of the BDF scheme, which is also its number of previous solutions
    // (0 if stationary)
    unsigned int get_bdf_order() const
    {
      switch (scheme)
      {
        case Scheme::stationary:
          return 0;
        case Scheme::BDF1:
          return 1;
        case Scheme::BDF2:
          return 2;
      }
      DEAL_II_ASSERT_UNREACHABLE();
    }
  };

  struct Stabilization
  {
    // Enable SUPG/PSPG stabilization of the Navier-Stokes equations
    bool enable_supg;

    // Enable SUPG stabilization for the tracer equation of the Cahn-Hilliard
    // Navier-Stokes systems
    bool enable_tracer_supg;

    // Quasi-incompressible CHNS with enable_supg: add the fine-scale phase
    // flux phi v' to the phase equation (mass consistency of PSPG)
    bool enable_quasi_incompressible_mass_consistency;

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  template <int dim>
  class CahnHilliard
  {
  public:
    /**
     * Cahn-Hilliard Navier-Stokes model.
     *
     * - Abels: solenoidal velocity, Abels et al. (2012) diffusive inertia.
     * - QuasiIncompressible: mass-averaged velocity with the energy-stable
     *   Galerkin scheme of Brunk & ten Eikelder. See
     *   examples/incompressible_chns/quasi_incompressible/README.md.
     */
    enum class CHNSModel
    {
      Abels,
      QuasiIncompressible
    } chns_model = CHNSModel::Abels;

    enum class SurfaceTensionRepresentation
    {
      korteweg,
      laplace_beltrami
    };
    SurfaceTensionRepresentation surface_tension_representation =
      SurfaceTensionRepresentation::korteweg;

    enum class MobilityModel
    {
      // M(phi) = mobility
      constant,
      // M(phi) = prefactor * epsilon^2 * |1 - phi^2|
      degenerate_absolute
    } mobility_model;

    double mobility;
    // Multiply either base mobility by min((rho_bar/rho_tilde)^2, cap).
    bool   enable_density_mobility_compensation = false;
    double density_mobility_compensation_cap    = 2.5e5;
    // Nodal, lumped Moreau-Yosida penalty below phi = -1 (zero disables it).
    double phase_lower_bound_penalty_coefficient = 0.;
    // Implicit reconstructed profile flux added to the shared phase and
    // continuity flux (quasi_incompressible only).
    bool   enable_profile_correction   = false;
    double profile_correction_strength = 0.6;
    // Keep only the compressive part of the correction (b > 0), which has
    // a non-negative tangential diffusivity.
    bool profile_correction_one_sided = false;
    bool enhanced_profile_correction = false;
    bool profile_correction_frozen_normal = false;
    // Enhanced correction only: false puts C in the phase row only (mass flux
    // rho v - rho'(phi) C, relative convection in momentum).
    bool profile_correction_in_continuity = true;
    bool enable_profile_correction_strain_scaling = false;
    double profile_correction_strain_target_iso = 0.9999;
    double profile_correction_strain_safety = 2.;
    // Prefactor m0 of the degenerate_absolute mobility.
    double degenerate_absolute_mobility_prefactor;
    // TEST ONLY: replace the continuity row by the mass balance
    // d rho/dt + div(rho v) = 0 (quasi_incompressible only).
    bool quasi_incompressible_mass_continuity = false;
    // Clip the phase of the BDF history to [-1, 1] at its dofs before each
    // time step (quasi_incompressible only, not conservative).
    bool quasi_incompressible_clip_previous_phase = false;
    // Write quasi_incompressible_diagnostics.csv at every time step.
    bool write_quasi_incompressible_diagnostics;
    // Identify opposite faces 2d and 2d+1 of a colorized rectangle.
    bool   quasi_incompressible_periodic_box;
    double surface_tension;
    double epsilon_interface;
    bool   with_tracer_limiter;

    // Mesh forcing parameters : these parameters control the behavior of the
    // source term in the pseudosolid equation, in the CHNS-ALE model
    // FIXME: use more explicit names, when the formulation has been decided
    double alpha;
    double beta;

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  struct Elasticity
  {
    // If true, then the provided position source term is to be evaluated on
    // the current mesh, and not on the reference mesh where the elasticity
    // equation is solved (that is, we evaluate f(x(X)) instead of f(X).
    bool enable_source_term_on_current_mesh;

    // The source term on current mesh is enforced with a continuation method,
    // starting at min_coeff * f(x(X)) and progressing until max_coeff * f(x(X))
    double min_current_mesh_source_term_multiplier;
    double max_current_mesh_source_term_multiplier;

    // Number of steps to use in the continuation method when the source term
    // is applied on the current configuration.
    unsigned int n_continuation_steps;

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  struct CheckpointRestart
  {
    bool enable;

    // If true, restart simulation from the checkpoint given by restart_from
    bool restart;

    // Prefix of the checkpoint directories <prefix>_<time step>.chk
    std::string prefix;

    // Checkpoint directory to restart from, or "latest"
    std::string restart_from;

    // Write checkpoint every N time steps
    unsigned int checkpoint_frequency;

    // Number of checkpoint directories to keep (0 to keep all of them)
    unsigned int n_checkpoints_to_keep;

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  struct MMS
  {
    bool enable;

    // The type of study to perform : refinement in space and/or time
    enum class Type
    {
      space,
      time,
      spacetime
    } type;

    // The Lp norm used to compute the error in time
    // The norm for the error in space is given through norms_to_compute
    // FIXME: do the same for the time
    enum class TimeLpNorm
    {
      L1,
      L2,
      Linfty,
      final_time
    } time_norm;

    // Subtract the mean value from the exact pressure solution.
    // This must be enabled when performing a convergence study while also
    // enforcing a zero-mean pressure solution, otherwise both functions
    // differ by the constant mean.
    bool subtract_mean_pressure;

    // Force the use of the provided source term in the "Source terms" section,
    // even during a convergence study. This can be used when the provided exact
    // solution is really a solution of the system of PDEs for the given source
    // terms. In that case, the source terms obtained from the MMS are not set.
    bool force_source_term;

    unsigned int n_convergence;
    unsigned int current_step = 0;
    int          run_only_step;

    // FIXME: remove these, and use only the options from the "Mesh" section
    bool use_deal_ii_cube_mesh;
    bool use_deal_ii_holed_plate_mesh;

    std::string  mesh_prefix;
    unsigned int first_mesh_index;
    unsigned int mesh_suffix = 0;

    std::vector<VectorTools::NormType> norms_to_compute;

    bool         use_space_convergence_mesh;
    unsigned int spatial_mesh_index;
    double       time_step_reduction_factor;

    // Options to write the convergence rates to a file
    bool        write_convergence_table_to_file;
    std::string convergence_file_prefix;
    bool        compute_rates_only_at_end;

    // Print the errors for each time step in console
    bool        print_unsteady_errors_to_console;
    bool        print_unsteady_errors_to_file;
    std::string unsteady_errors_file_prefix;

    // For anisotropic mesh adaptation, the target number of vertices for the
    // current convergence step
    // FIXME: the GenericSolver should use the full parameters and modify the
    // metric field parameters instead of duplicating this information
    unsigned int n_target_vertices;
    unsigned int n_target_vertices_multiplier;

    unsigned int n_time_intervals_multiplier;

    void override_mesh_filename(Mesh &mesh_param, const unsigned int index)
    {
      mesh_param.filename = mesh_prefix + std::to_string(index) + ".msh";
    }

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  /**
   * Fluid-structure interaction
   */
  template <int dim>
  struct FSI
  {
    Verbosity verbosity;

    bool enable_coupling;

    // True if using a zero mass evolution equation.
    // This avoids using arbitrary threshold on the mass of the solid to
    // determine which model to use.
    bool zero_mass_model;

    double spring_constant;
    double damping;
    double mass;

    double cylinder_radius;
    double cylinder_length;

    Point<dim> cylinder_center;

    // Initial velocity of the solid
    Tensor<1, dim> initial_velocity;

    /**
     * Parameters controlling the rigid body rotation of the solid.
     * Only implemented for the zero-mass model for now.
     */
    struct RigidBodyRotation
    {
      // Enable rotation around center of rotation
      bool enable;

      // Fixed center of rotation
      Point<dim> center;
    } rotation;

    bool fix_z_component;

    bool compute_error_on_forces;

    enum class CouplingStrategy : unsigned int
    {
      all_position_to_all_lambda = 0,

      local_position_master_to_all_lambda = 1,

      global_position_master_to_all_lambda = 2,

      local_position_master_to_lambda_accumulators = 3,

      global_position_master_to_global_accumulator = 4,

    } coupling;

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  /**
   * Solution and derivatives recovery
   */
  struct SolutionRecovery
  {
    Verbosity verbosity;

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };

  /**
   * Options for debugging
   */
  struct Debug
  {
    Verbosity    verbosity;
    bool         write_dealii_mesh_as_msh;
    bool         write_partition_pos_gmsh;
    bool         apply_exact_solution;
    bool         fsi_apply_erroneous_coupling;
    bool         fsi_check_mms_on_boundary;
    unsigned int fsi_coupling_option;

    void declare_parameters(ParameterHandler &prm);
    void read_parameters(ParameterHandler &prm);
  };
} // namespace Parameters

#endif
