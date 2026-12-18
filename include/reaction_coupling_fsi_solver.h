#ifndef REACTION_COUPLING_FSI_SOLVER_H
#define REACTION_COUPLING_FSI_SOLVER_H

#include <monolithic_fsi_solver.h>

// Only the twist is independent. The BDF pose and both FE traces are lifted.
template <int dim>
class ReactionCouplingFSISolver : public NavierStokesSolver<dim, true>
{
  using Scratch = NavierStokesScratch::ScratchData<
    dim, NavierStokesScratch::pseudo_solid>;
  using Copy = CopyDataBase<1>;
  using Index = types::global_dof_index;
  using Cell = typename DoFHandler<dim>::active_cell_iterator;

public:
  explicit ReactionCouplingFSISolver(const ParameterReader<dim> &param);
  void setup_assemblers() override;
  void create_scratch_data() override;
  void create_solver_specific_constraints_data() override;
  void create_solver_specific_zero_constraints() override;
  void create_solver_specific_nonzero_constraints() override;
  void create_sparsity_pattern() override;
  void assemble_matrix() override;
  void assemble_rhs() override;
  void solve_linear_system() override;
  void solver_specific_post_processing() override;
  void compare_analytical_matrix_with_fd() override;
  void assemble_local_matrix(const Cell &, Scratch &, Copy &);
  void assemble_local_rhs(const Cell &, Scratch &, Copy &);
  void copy_local_to_global_matrix(const Copy &);
  void copy_local_to_global_rhs(const Copy &);
  Tensor<1, dim> recover_interface_force(types::boundary_id id) const;

private:
  const FESystem<dim> &get_fe_system() const override { return *fe; }
  bool uses_hp_capabilities() const override { return false; }
  std::vector<std::pair<std::string, unsigned int>>
  get_additional_variables_description() const override { return {}; }

  static constexpr unsigned int modes = dim == 2 ? 3 : 6;
  using Twist = Tensor<1, modes>;
  using Vec = Tensor<1, 3>;
  using Quaternion = Tensor<1, 4>;
  struct Body
  {
    Twist q, momentum;
    Vec displacement;
    Quaternion orientation;
  };
  struct Trace
  {
    bool velocity;
    unsigned int component;
    Vec offset;
    double value;
    Twist test, trial;
    Tensor<2, modes> dtest;
  };

  void update_body(const Twist &);
  void distribute_nonzero_constraints() override;
  void filter_trace(AffineConstraints<double> &, bool);
  std::vector<Index> reduced_indices(const std::vector<Index> &) const;
  Twist resultant() const;

  Body body;
  std::array<Body, 2> history;
  Twist base, load;
  Tensor<2, modes> tangent;
  // Full twist indices [first_mode, end_mode) map to compact MUMPS slots.
  unsigned int first_mode = 0, end_mode = modes;
  unsigned int n_modes() const { return end_mode - first_mode; }
  std::vector<Index> slots;
  Index slot(unsigned int mode) const { return slots[mode - first_mode]; }
  std::map<Index, Trace> trace;
  std::unique_ptr<FESystem<dim>> fe;
  std::unique_ptr<Scratch> scratch;
  std::vector<std::unique_ptr<Assembly::AssemblerBase<Scratch, Copy>>> assemblers;
  types::boundary_id boundary = numbers::invalid_boundary_id;
  IndexSet relevant;
  LA::ParVectorType reactions;
  std::vector<PetscInt> independent;
  std::unique_ptr<LA::ParMatrixType> reduced_matrix;
  void check_reduced_jacobian();
};

#endif
