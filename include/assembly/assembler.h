#ifndef ASSEMBLER_H
#define ASSEMBLER_H

#include <deal.II/base/observer_pointer.h>

#include <type_traits>

/**
 * A namespace gathering the assembly routines, each associated with a volume
 * or boundary weak form.
 */
namespace Assembly
{
  using namespace dealii;

  /**
   * Combination of assembly flags as a type, to pass them as an argument to a
   * generic lambda (C++17 has no lambdas with explicit template parameters).
   * The value is retrieved with decltype(flags)::value, and keeps the type of
   * the flags (e.g., IncompressibleNavierStokes::AssemblyFlags).
   */
  template <auto flags>
  using Flags = std::integral_constant<decltype(flags), flags>;

  namespace internal
  {
    /**
     * Combine assembly flags. The built-in operator returns the underlying
     * integer type, which cannot be used as an AssemblyFlags template argument.
     *
     * Each namespace defining an AssemblyFlags enum enables this operator with
     * a using-declaration (using internal::operator|;). It is kept out of the
     * Assembly namespace so as not to apply to other enums.
     */
    template <typename AssemblyFlags,
              typename = std::enable_if_t<std::is_enum_v<AssemblyFlags>>>
    constexpr AssemblyFlags operator|(const AssemblyFlags f1,
                                      const AssemblyFlags f2)
    {
      using T = std::underlying_type_t<AssemblyFlags>;
      return static_cast<AssemblyFlags>(static_cast<T>(f1) |
                                        static_cast<T>(f2));
    }
  } // namespace internal

  /**
   * Base class for an object whose job is to assemble equations on an element,
   * that is, to increment the local matrix and right-hand side vector.
   *
   * This design is borrowed from the chaos-polymtl/lethe project.
   */
  template <typename ScratchData, typename CopyData>
  class AssemblerBase : public EnableObserverPointer
  {
  public:
    /**
     * Assemble the local matrix on an element, and store the result in the
     * @p copy_data. The @p scratch_data must have been reinit'ed on that
     * element before calling this function.
     */
    virtual void assemble_matrix(const ScratchData &scratch_data,
                                 CopyData          &copy_data) const = 0;

    /**
     * Assemble the local right-hand side on an element, and store the result in
     * the @p copy_data. The @p scratch_data must have been reinit'ed on that
     * element before calling this function.
     */
    virtual void assemble_rhs(const ScratchData &scratch_data,
                              CopyData          &copy_data) const = 0;

    /**
     * Return true if this assembler reads the data computed on the boundary
     * faces of the elements (e.g., to assemble boundary conditions in weak
     * form).
     */
    virtual bool uses_face_data() const { return false; }
  };
} // namespace Assembly

#endif
