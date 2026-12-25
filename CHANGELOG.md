
# Change Log
All notable changes to this project will be documented in this file.
The format is based on [Keep a Changelog](http://keepachangelog.com/).
Please use the tags "Added", "Changed" or "Fixed", depending on the nature of the changes.

## [Unreleased]

### Changed
Faster assembly of the CHNS matrix, with unchanged results up to round-off [#139](https://github.com/arthurbawin/fez/pull/139):
- The local matrix is assembled one equation at a time: the rows of each equation loop over the columns of each variable separately, which skips the blocks of uncoupled variables. The quantities that only depend on the column are computed once per quadrature point, in a thread-local workspace.
- For a velocity space made of `dim` copies of the same scalar element (e.g., Lagrange elements), the momentum equation is assembled with scalar forms instead of tensor forms, and its velocity-velocity block by pairs of scalar shape functions.

### Added
New parameter `reference assemblers` in the `Debug` subsection (false by default), to assemble the CHNS matrix with its reference implementation, written with the tensor forms, instead of the optimized one. Duplicated CHNS tests (`*_reference_assemblers`) check that both give the same results. [#139](https://github.com/arthurbawin/fez/pull/139)

## [0.0.0] 2026-12-24

### Changed
Refactor the handling of boundary conditions, part 3: partial Dirichlet conditions on the velocity and mesh position, weak traction on the free velocity components, deal.II override for tangential flux constraints, flux constraints added one boundary at a time, remove `exact_normal_tangential`, `open_mms` and `pressure_mms`, reject traction data that is not used, debug check of the net flux of the prescribed velocity when the pressure is defined up to a constant. [#159](https://github.com/arthurbawin/fez/pull/159)

### Fixed
Homogeneous flux constraints (Newton corrections) of the mesh position `slip` and `exact_slip` boundary conditions now have zero inhomogeneities. [#159](https://github.com/arthurbawin/fez/pull/159)

## [0.0.0] 2026-12-23

### Added
Add regression tests for ScalarFunctionFromComponents. [#124](https://github.com/arthurbawin/fez/pull/124)

Refactor the handling of boundary conditions, part 2: pressure nullspace check for incompressible solvers, refactor BC classes as in deal.II, common functions for temperature and Cahn-Hilliard boundary conditions, pressure constraints grouped in apply_pressure_constraints(), use switch in apply_*_boundary_conditions(), group BC parameter checks. [#156](https://github.com/arthurbawin/fez/pull/156)

Refactor the handling of boundary conditions, part 1: split boundary_conditions.h into boundary_condition_tools.h, use one BC type enumeration per physics type, rename and group the MMS BC types. [#155](https://github.com/arthurbawin/fez/pull/155)

Return 0 in ScalarFunctionFromComponents instead of throwing for remaining components. [#156](https://github.com/arthurbawin/fez/pull/156)

## [0.0.0] 2026-12-22

### Added
Periodic boundary conditions on fixed meshes. [#154](https://github.com/arthurbawin/fez/pull/154)

### Fixed
Boundary conditions of boundary 0 no longer constrain the outer faces of the ghost layer on fully distributed triangulations. [#154](https://github.com/arthurbawin/fez/pull/154)

## [0.0.0] 2026-12-21

### Added
Test restarting an unsteady simulation from a stationary checkpoint (fixed in #146). [#118](https://github.com/arthurbawin/fez/pull/118)

Semi-implicit time integration schemes `SBDFk` for k = 1, 2, 3. Only applied in IncompressibleNSAssemblers for now (NSSolver, NSSolverLambda). [#153](https://github.com/arthurbawin/fez/pull/153)

### Fixed
Fix the BDF coefficients of the first step after restarting with a different time step, without time step adaptation. [#132](https://github.com/arthurbawin/fez/pull/132)

### Fixed
Fix SUPG/PSPG parameter computation for CHNS in 2D. [#131](https://github.com/arthurbawin/fez/pull/131)

## [0.0.0] 2026-12-20

### Added
Incompressible Navier-Stokes solver with a solid body, solve in the frame of the body (`incompressible_ns_body_frame`, `NSSolverBodyFrame`). New `Postprocessing/rigid body motion`, and preset manufactured solution `body frame radial kernel`. Checkpoint for auxiliary states, which invalidates previous checkpoints. [#150](https://github.com/arthurbawin/fez/pull/150)

### Fixed
Attach manifolds to preset meshes when restarting from checkpoint, as they are not saved with the triangulation. Fix transfinite manifolds of preset meshes with fully distributed triangulations. [#151](https://github.com/arthurbawin/fez/pull/151)

Fix transfinite manifolds on p::f triangulations with deal.II 9.9.0-pre. Attach manifolds when converting to simplices. Fix quadrature rule in `compute_global_mean_value`. [#152](https://github.com/arthurbawin/fez/pull/152)

Check for NaNs explicitly when computing Linfty error norms (in time). [#150](https://github.com/arthurbawin/fez/pull/150)

### Changed
`FSI/fix z component` is replaced by `FSI/free directions`. Resolve `include`s in parameter files w.r.t. the directory of the parameter file, instead of working directory, to simplify tests with `*_common.prm`. Other paths remain relative to working directory. [#150](https://github.com/arthurbawin/fez/pull/150)

## [0.0.0] 2026-12-12

### Added
Option `error estimator = kelly|vorticity` (`Mesh/Adaptation/Local refinement`, default `kelly`) for AMR with Navier-Stokes solvers. A vorticity indicator $h_K ||curl(u)||_{L2(K)}$ refines the cells crossed by the vortices of a wake, which the Kelly estimate of the velocity, dominated by the boundary and shear layers, leaves coarse. [#149](https://github.com/arthurbawin/fez/pull/149)

## [0.0.0] 2026-12-07

### Added
BDF3 time integration (`scheme = BDF3`), with truncation error estimate for time step adaptation. With `bdf start method = BDF1`, the order now ramps up over the starting steps (BDF1, then BDF2 for BDF3). [#146](https://github.com/arthurbawin/fez/pull/146)

Starting method `bdf start method = BDF1 extrapolated` for the NS solvers on fixed meshes: the k - 1 starting steps of BDF of order k have the full time step and are computed by Richardson extrapolation of sequences of 1, 2, ..., 2^L BDF1 sub-steps (`bdf start extrapolation levels` L, default k - 1), which keeps the order of the scheme, unlike the BDF1 start. [#146](https://github.com/arthurbawin/fez/pull/146)

Option `viscous term = laplace|divergence` (in new subsection `Navier Stokes`, default `laplace`) for the incompressible Navier-Stokes solver. Formulation choices for the NS equations are a bit all over the place, and will be moved to this subsection in upcoming changes. [#148](https://github.com/arthurbawin/fez/pull/148)

### Changed
The step ratio of the variable-step BDF2 and BDF3 schemes is bounded 1% below their zero-stability limits (99% of 1 + sqrt(2) (BDF2) or 1.476 (BDF3, from Calvo, Grande and Grigorieff, 1990)). [#146](https://github.com/arthurbawin/fez/pull/146)

The BDF starting method `initial condition` is replaced by `exact solution`, only allowed with a manufactured solution or `apply exact solution`, and the default `bdf start method` is now `BDF1`. [#147](https://github.com/arthurbawin/fez/pull/147)

Type safety for the assembly flags (unsigned int changed to AssemblyFlags, with an associated operator|), and removed the default flags. These are now selected in setup_assemblers() of the relevant solvers (NS and CHNS). [#148](https://github.com/arthurbawin/fez/pull/148)

### Fixed
When restarting an unsteady simulation from a stationary checkpoint, the BDF coefficients are resized like the times and time steps: the checkpoint restored a vector of a single coefficient, which the coefficients of the BDF scheme overflowed. [#146](https://github.com/arthurbawin/fez/pull/146)

## [0.0.0] 2026-12-06

### Added
Norms for time convergence studies: implement `L2`, and add `final time` (`Manufactured solution/Time convergence/norm`). [#143](https://github.com/arthurbawin/fez/pull/143)

Option `initial guess extrapolation degree` (`Time integration`, default 0) for the Navier-Stokes solvers on fixed meshes: the Newton initial guess of each time step is the polynomial extrapolation of the last k + 1 solutions instead of the previous solution, which typically reduces the number of Newton iterations. Only the previous solutions of the BDF scheme are used, so k is at most the order of the scheme minus 1 (linear extrapolation with BDF2). [#145](https://github.com/arthurbawin/fez/pull/145)

Time step adaptation options (`Time integration/Adaptation`): `safety factor`, and a threshold on increases (`min timestep increase`, `min steps between increases`), since each change of time step usually costs a new matrix assembly and factorization; `error norm = max|weighted rms` for the BDF truncation error, the weighted rms norm being the root mean square of e_i / (`absolute tolerance` + `relative tolerance` |u_i|) over the dofs of the `error variables`, compared with 1 (the absolute tolerance must be positive; both tolerances are halved at each step of a time convergence study, like the target errors). The defaults keep the previous behaviour. [#145](https://github.com/arthurbawin/fez/pull/145)

### Changed
Time step adaptation parameters are grouped in `Parameters::TimeIntegration::Adaptation::bdf_error` (BDF truncation error: error norm, target errors, tolerances, error variables, rejection) and `cfl` (target CFL, rejection). A time step rejected for a large error now prints the error ratio of the chosen norm, without the variable name. [#145](https://github.com/arthurbawin/fez/pull/145)

### Fixed
Have `get_matrix_rows()` create the end iterator of the row only once instead of at each entry. PETSc copies the next nonempty row, so the cost was the product of the lengths of the row and of the next row. This only matters for long rows, such as rows into which many constrained dofs are condensed. [#144](https://github.com/arthurbawin/fez/pull/144)

The BDF error estimator used to read ghosted dofs (without consequence), now it only reads the locally owned dofs. [#145](https://github.com/arthurbawin/fez/pull/145)

## [0.0.0] 2026-12-04

### Changed
The `decrease tolerance` of `Nonlinear solver/reassembly heuristic` must now be in [0, 1), and the reassembly parameters have a dedicated struct. [#141](https://github.com/arthurbawin/fez/pull/141)

Revert 3D jacobian matrix test to forward differences and shorten it, to avoid timeout. [#142](https://github.com/arthurbawin/fez/pull/142)

### Added
Option `reuse across time steps` in `Nonlinear solver/reassembly heuristic` (limited by `max time steps with same matrix`): allows reusing the matrix across time steps, not only during a single Newton solve. See the heuristic in newton_solver.h for details. Without this option, the matrix is assembled at the first Newton iteration of each time step. Disabled by default. [#141](https://github.com/arthurbawin/fez/pull/141)

## [0.0.0] 2026-12-03

### Changed
Go back to "flat" FESystems, instead of nested systems where the vector-valued fields are themselves FESystems (e.g., `FESystem(FE_Q(p) ^ dim, FE_Q(q))`, instead of a nested `FESystem(FESystem(FE_Q(p) ^ dim), FE_Q(q))`. This was done to avoid a throw in map_dofs_to_support_points, but this comes with a slight performance decrease: map_dofs_to_support_points_by_component bypasses the problem instead. This will also allow to use MatrixFree tools out of the box. [#140](https://github.com/arthurbawin/fez/pull/140)

## [0.0.0] 2026-12-02

### Fixed
The monolithic FSI solver prints the number of nonzeros of the matrix only in serial. In parallel, this number depends on the mesh partition, which may differ across platforms, and made the `monolithic_fsi/cylinder_3d.mpirun=6` tests fail. [#138](https://github.com/arthurbawin/fez/pull/138)

Comparing an analytic Jacobian with its finite differences approximation now simply prints a match within the tolerances, instead of the maximum error, which is dominated by round-off and differs between platforms (compiler, FMA instructions, BLAS of the linear solver). The errors are printed if the matrices do not match. [#137](https://github.com/arthurbawin/fez/pull/137)

### Added
Added a centered scheme for Jacobian evaluation with finite differences.
The steps are now scaled by the magnitude of each dof, h = sqrt(eps) max(1, |u_j|), instead of a fixed h = 1e-8, and the centered step is h = eps^(1/3) max(1, |u_j|). The `jacobian_*` tests now use centered differences, with stricter tolerances (1e-7/1e-8 instead of 1e-4/1e-5 previously). [#137](https://github.com/arthurbawin/fez/pull/137)

## [0.0.0] 2026-12-01

### Changed
Faster evaluation of the source terms, with unchanged results [#134](https://github.com/arthurbawin/fez/pull/134):
- With manufactured solutions, the source terms at the cell quadrature points are cached (new `SourceTermCache`, in `source_terms.h`), and evaluated once per time step on a fixed mesh instead of at each assembly.
- Source terms given as constants in the parameter file (e.g., the default zero source terms) are replaced by a `Functions::ConstantFunction` in all solvers, instead of being evaluated by the parser at each quadrature point.
- The manufactured source terms evaluate the derivatives of the exact solution only once: the gradient and Hessian of a `ParsedFunctionSD` are evaluated with a single parser call, the divergence is computed from the gradient, and the vector Laplacian and gradient of the divergence from the same Hessians. The constant components of a `ParsedFunctionSD` (e.g., constant Lamé coefficients) are no longer evaluated by the parser.

## [0.0.0] 2026-11-29

### Changed
The postprocessing tables of `PostProcessingHandler` are stored in a single map, keyed by the names in the new `PostProcessingTables` namespace. `write_forces()` and `write_structure_mean_position()` are replaced by `PostProcessingHandler::write_table(key, out)` and `NavierStokesSolver::write_postprocessing_table(key, out)`. [#133](https://github.com/arthurbawin/fez/pull/133)

Faster `ScratchData::reinit()` for the Navier-Stokes based solvers, with unchanged results up to round-off [#135](https://github.com/arthurbawin/fez/pull/135):
- The fields of the current and previous solutions are evaluated from the local dof values of the cell (`get_*_from_local_dof_values`), gathered once per cell, instead of reading the global vectors for each field, on the cells and on their boundary faces (`get_function_values`, etc.).
- The cell shape functions of each variable are only evaluated at the dofs of this variable (new lists `velocity_dofs`, `pressure_dofs`, etc.), directly through the `FEValues` instead of the `FEValuesViews`. The symmetric gradient and divergence of the velocity are computed from its gradient. This requires primitive finite elements (e.g., Lagrange elements).
- Data on the boundary faces are only computed if at least one assembler of the solver reads them (with the exception of the compressible solver, which does not yet have assemblers).

The solvers now call `NavierStokesSolver::setup_scratch_data()` with their assemblers in `create_scratch_data()`, which also attaches the source term cache with manufactured solutions. [#135](https://github.com/arthurbawin/fez/pull/135)

### Fixed
The check that the forces on the slices add up to the force on the boundary uses a relative tolerance, instead of an absolute one that could fail for large forces. A table or .pvd file that cannot be opened now throws, instead of silently skipping the output. Requesting the integral of a variable the solver does not have now throws in release builds too. [#133](https://github.com/arthurbawin/fez/pull/133)

## [0.0.0] 2026-11-17

### Fixed
In the BDF error estimator, reinitialize the additional BDF history vector after MPI repartitioning, even when the global number of DoFs is unchanged. This prevents incompatible local vector sizes after mesh adaptation when time step adaptation based on BDF truncation error is enabled. The vector is also no longer unnecessarily stored with CFL-based time stepping. [#128](https://github.com/arthurbawin/fez/pull/128)

### Changed
`TimeHandler::attach_data_to_error_estimator()` renamed `reinit_error_estimator()`, and also takes the locally owned dofs and the MPI communicator. [#128](https://github.com/arthurbawin/fez/pull/128)

Serialize the postprocessing handler, to write full .pvd and postprocessing files after restart.
The solution restored from a checkpoint is no longer postprocessed a second time, so a restarted simulation writes the same files as an uninterrupted one. Checkpoints written before this change are now invalid, and can no longer be read. [#129](https://github.com/arthurbawin/fez/pull/129)

Each checkpoint is now written to its own directory `<prefix>_<N>.chk` in the output directory, with `N` the time step padded with zeros to 6 digits, instead of overwriting the previous checkpoint. An existing directory for the same time step is renamed to `<prefix>_<N>.bak<k>.chk`. The `Checkpoint Restart` parameter `checkpoint file` is renamed `checkpoint prefix`. The new parameter `restart from` selects the checkpoint directory to restart from (`latest` by default), and `checkpoints to keep` limits the number of kept checkpoint directories (all of them by default). A restart with a different number of MPI processes than the checkpoint now throws an error. The state of the solver is now written to binary instead of text archives, which are about 3 times smaller and faster to write and read, but can only be read on machines with the same byte order and integer sizes, e.g., deal.II built with the same index size. [#129](https://github.com/arthurbawin/fez/pull/129)

## [0.0.0] 2026-11-16

### Changed
Renamed the standalone `linear_elasticity` solver to `elasticity`, including its classes, examples, tests and VTU output suffix. Rename the `Linear elasticity` parameter subsection to `Elasticity`, and `Linear solver/linear elasticity` to `Linear solver/elasticity` in existing parameter files. The `linear elasticity` constitutive model and the numerical algorithms are unchanged. [#125](https://github.com/arthurbawin/fez/pull/125)

## [0.0.0] 2026-11-14

### Fixed
Removed erroneous face contribution to the Jacobian matrix when applying weak pressure boundary conditions in the compressible solver. [#117](https://github.com/arthurbawin/fez/pull/117)

## [0.0.0] 2026-11-13

### Added
Added indentation tools for the parameters files (in tests/ and examples/), and updated pull request template accordingly. Indented all .prm files. [#116](https://github.com/arthurbawin/fez/pull/116)

## [0.0.0] 2026-11-10

### Fixed
Some bugs in the Newton line search [#111](https://github.com/arthurbawin/fez/pull/111):
- The full Newton step was compared against the residual of the previous iteration,
and each trial with alpha < 1 was compared against the previous trial residual.
- When no step was acceptable, backtracking would accept a rejected larger step, possibly with increased residual. Now the search fails if no alpha was able to reduce the residual.
- The last Newton iteration would not be printed as the ones before when line search was enabled.
- Nonfinite (e.g., with NaNs from an inverted mesh) residuals are rejected. Without line search, the solver fails when it encounters a nonfinite residual. In the line search, the residual is rejected, then we try again with a smaller alpha, to accept a smaller mesh deformation yielding a valid mesh.

### Changed
Newton line search : 
- There is now a dedicated parameter subsection for the Line search, the .prm files have been modified accordingly.
- Armijo condition now accepts reduction starting from 1 - 1e-4 * alpha, instead of the very stringent 0.1.
- The residual is allowed to increase, and is compared to the maximum accepted residual within the last N residuals in memory. Setting a memory of N = 1 residual falls back to the default Armijo criterion, and allows only residual reduction.
- The hardcoded number of backtracking step is now a user parameter, whose default is 4.
- An accepted step with alpha = 1 no longer prints a "Line search with alpha = 1." status, which is redundant noise with the Newton iteration summary. [#111](https://github.com/arthurbawin/fez/pull/111)

## [0.0.0] 2026-11-09

### Fixed
Prevent finding duplicate Lagrange multiplier DoF indices when assigning e.g. force accumulators in the monolithic FSI solver. Shared vertices and edges are now counted only once when selecting unused DoFs. [#110](https://github.com/arthurbawin/fez/pull/110)

## [0.0.0] 2026-11-05

### Fixed
Add forgotten artifical rotation contribution in LagrangeMultiplier::WeakNoSlipAssembler matrix computation. [#109](https://github.com/arthurbawin/fez/pull/109)

## [0.0.0] 2026-11-04

### Added
Added a pull request template. [#113](https://github.com/arthurbawin/fez/pull/113)

### Changed
Reworked the derived MUMPS solver (SparseDirectMUMPSReuse). If the factorization failed because of a memory allocation too small, then the solve is tried again with a memory increase for MUMPS (up to 5 times, or up to the maximum allowed relative or absolute memory increase). [#103](https://github.com/arthurbawin/fez/pull/103)

## [0.0.0] 2026-11-03

### Changed
Improved reproducibility of anisotropic mesh adaptation tests across platforms [#83](https://github.com/arthurbawin/fez/pull/83):
 - Metric tensor coefficients given to MMG are rounded to 20 significant bits (about 6 significant digits) of their binary mantissa, using exact operations. The previous rounding kept a fixed number of decimal places, i.e., more significant digits for large coefficients.
 - When testing is enabled, the bundled MMG is compiled with `-ffp-contract=off` (GCC and Clang), so that it does not use fused multiply-adds (on by default with Clang on arm64) and performs the same floating-point operations on all platforms.

### Added
Added 2D unsteady anisotropic mesh adaptation tests with the transient fixed-point method, for an MMS with the heat solver, and a rising bubble with the CHNS solver. [#83](https://github.com/arthurbawin/fez/pull/83) 

## [0.0.0] 2026-11-02

### Changed
Reworked the linear solvers into the `LinearSolvers` namespace [#105](https://github.com/arthurbawin/fez/pull/105):
 - The "tolerance" parameter is replaced by "absolute tolerance" and "relative tolerance": iterative solvers stop when the residual norm is below the absolute tolerance, or below the relative tolerance times the initial residual norm.
 - The preconditioner is now chosen with the "preconditioner" parameter, which defaults to none. Previously, GMRES always used ILU and CG always used block Jacobi.
 - `solve_gmres` is templated on the preconditioner type, and returns the number of iterations and whether GMRES converged. A non-converged GMRES solve now prints a warning and its last iterate is used as an inexact Newton update, instead of throwing.
 - The Navier-Stokes base class delegates iterative solves to the derived solvers, which choose the suitable solvers and preconditioners. The incompressible NS solver supports GMRES; the heat and linear elasticity solvers support MUMPS and CG.

Renamed the tests whose output depends on optional deal.II features to state them explicitly (e.g. `with_p4est=true`, `with_lapack=true`, PETSc version and hypre), and moved the tree-based adaptation tests to the directories of their physics. [#105](https://github.com/arthurbawin/fez/pull/105)

Shortened most tests and enabled caching previously built files with ccache, to speedup CI pipelines. [#106](https://github.com/arthurbawin/fez/pull/106)

Add the possible tests dependencies in their name, as for deal.II tests (e.g., with_pest=true). This groups the tests with their solver, and removes the "tests/tree_based_adaptation" directory. [#107](https://github.com/arthurbawin/fez/pull/107)
 
### Added
Added an AMG preconditioner for the GMRES solves of the incompressible NS solver, using hypre's BoomerAMG through PETSc, with an ILU smoother. For P1-P1 and Q1-Q1 elements, the block size of the system matrix is set to the number of components, and BoomerAMG coarsens nodes rather than individual dofs. Requires PETSc 3.22 or higher, configured with hypre. [#105](https://github.com/arthurbawin/fez/pull/105)

Added a preconditioner rebuild heuristic for the incompressible NS solver [#105](https://github.com/arthurbawin/fez/pull/105):
 - Steady problems rebuild the preconditioner at each linear solve.
 - Unsteady problems reuse it across Newton iterations and time steps, and rebuild it after a mesh or dof change, a change of the leading BDF coefficient (time step or BDF order), a non-converged GMRES solve, or when the GMRES iterations exceed both 1.5 times, and 5 more than, those of the first solve with the current preconditioner.
 - If GMRES does not converge with a reused preconditioner, the preconditioner is rebuilt and the system is solved again once.
 - The Newton solver output now prints "(P)" next to the residual when the preconditioner was rebuilt.

Added the following parameters to the "Linear solver" subsection: "preconditioner" (none, ilu, block_jacobi or amg), "absolute tolerance", "relative tolerance", "max krylov vectors" (GMRES restart length) and "right preconditioning" (right or left preconditioning for GMRES). [#105](https://github.com/arthurbawin/fez/pull/105)

## [0.0.0] 2026-10-29
 
### Changed
Modified the lgpi mesh preset to be more axis aligned. [#102](https://github.com/arthurbawin/fez/pull/102)

## [0.0.0] 2026-10-22
 
### Added
Added the "lgpi" deal.II preset mesh (2D only) for the large gas pocket impact benchmark: a rectangular box minus a quarter ellipse in the bottom left corner. [#99](https://github.com/arthurbawin/fez/pull/99)

### Fixed
Fixed bugs found while reviewing the solvers, assemblers and mesh adaptation tools [#100](https://github.com/arthurbawin/fez/pull/100):
 - Linear elasticity: the ScratchData `components` vector was sized with the number of quadrature points instead of the number of dofs per cell, causing out-of-bounds writes.
 - NS with Lagrange multiplier: the time error estimator was never attached (crash with adaptive time stepping), and the hp line identities loops now skip artificial cells.
 - Monolithic FSI: owned boundary dofs only seen as boundary dofs by other ranks (3D) were missed when exchanging boundary dofs; the Lagrange multiplier error now uses the kinematic viscosity, consistent with the solved equations; fixed an MPI operator leak and made the rigid-body displacement check two-sided and across ranks; rigid-body rotation now throws at setup for unsupported coupling schemes.
 - CHNS: the MMS source term now uses the solver's parameters (consistent interface thickness during fixed-point updates) and the same tracer limiter as the ScratchData; an `open_mms` boundary condition now throws instead of being silently ignored.
 - Heat: the initial condition is now interpolated on the final mesh after initial (pre-)refinement, and constraints are applied to the exact solution.
 - Transient fixed point: previous solutions interpolated from the exact solution at the start of a subinterval were shifted by one time step; min/max refinement levels are now enforced on all levels for tree-based adaptation; space-time complexity and mesh counts are now accumulated as 64-bit integers.
 - Metric fields: ghost metrics are synchronized before the non-deterministic gradation, and after the deterministic one.
 - Function objects (source terms, exact solutions) now update their own time in `set_time()`, and component lookups in `MMSSolution` use the component ordering.
 - Per-time-step MMS errors and the Lagrange multiplier dof counts are now written from the root process only, and the parallel metric gradation only prints its progress when verbose.

### Changed
Removed the currently unsupported Trilinos code paths from the incompressible NS, CHNS, heat and compressible NS solvers. Added FIXME comments for known issues not addressed yet (compressible NS weak-pressure Jacobian and forced source term, moving-mesh solution transfer between time subintervals). [#100](https://github.com/arthurbawin/fez/pull/100)

## [0.0.0] 2026-06-04
 
### Changed
Merged both CopyData structures into a single one. [#61](https://github.com/arthurbawin/fez/pull/61)

Refactored ScratchData to use an integer template argument containing all the desired updates during call to the reinit function. [#62](https://github.com/arthurbawin/fez/pull/62)

## [0.0.0] 2026-05-29
 
### Added
Extended the transient fixed-point framework to the Navier-Stokes solver base class,
enabling unsteady metric-based mesh adaptation for Navier-Stokes derived solvers.
Improvement to the metric field interface to allow defining multiple metrics and choosing
one as the metric for mesh adaptation (e.g., their intersection). [#60](https://github.com/arthurbawin/fez/pull/60)

This has the following practical changes:
 - the "core" data structures (triangulation, dof_handler, present and previous solutions vectors) are stored in a TransientFixedPointData, which is in charge of their ownership (through unique_ptr). The plain data (for the triangulation, dof_handler, ...) in the NS class have been replaced by non-owning raw pointers.
 - postprocess_solution() is now called on the initial condition in the NS base class, since the Riemannian metric adapted to the initial time is required for unsteady metric-based adaptation. This changes tests which output the result of e.g. forces computations at each time step (the zero-th step has to be added). 
 
## [0.0.0] 2026-05-29
 
### Added
Adding reconstructions of derivatives of order 3.
[#59](https://github.com/arthurbawin/fez/pull/59)
