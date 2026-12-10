set(TEST_TARGET incompressible_chns)

string(TOLOWER ${CMAKE_BUILD_TYPE} _build_type)

deal_ii_pickup_tests()

# Quasi-incompressible CHNS: Python drivers which run the solver on the
# *_quasi_incompressible.prm fixtures and check the domain integrals, energy
# identities, convergence orders, restarts and MPI consistency.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(
    NAME incompressible_chns/quasi_enhanced_profile
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validate_quasi_enhanced_profile.py
      --solver $<TARGET_FILE:incompressible_chns>
      --workdir ${CMAKE_CURRENT_BINARY_DIR}/quasi_enhanced_profile)
  set_tests_properties(incompressible_chns/quasi_enhanced_profile
    PROPERTIES TIMEOUT 600 PROCESSORS 1
      FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
  add_test(
    NAME incompressible_chns/quasi_phase_only_profile
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validate_quasi_phase_only_profile.py
      --solver $<TARGET_FILE:incompressible_chns>
      --workdir ${CMAKE_CURRENT_BINARY_DIR}/quasi_phase_only_profile)
  set_tests_properties(incompressible_chns/quasi_phase_only_profile
    PROPERTIES TIMEOUT 600 PROCESSORS 1
      FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
  foreach(_suite jacobian mms)
    add_test(
      NAME incompressible_chns/quasi_lb_${_suite}
      COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/validate_quasi_laplace_beltrami.py
        --solver $<TARGET_FILE:incompressible_chns>
        --workdir ${CMAKE_CURRENT_BINARY_DIR}/quasi_lb_${_suite}
        --suite ${_suite})
    set_tests_properties(incompressible_chns/quasi_lb_${_suite}
      PROPERTIES TIMEOUT 1200 PROCESSORS 1
        FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
  endforeach()
  add_test(
    NAME incompressible_chns/quasi_lb_energy
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validate_quasi_lb_physics.py
      --solver $<TARGET_FILE:incompressible_chns>
      --workdir ${CMAKE_CURRENT_BINARY_DIR}/quasi_lb_energy --suite energy)
  set_tests_properties(incompressible_chns/quasi_lb_energy
    PROPERTIES TIMEOUT 300 PROCESSORS 1
      FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
  set(_pressure_gauge_mpi_args)
  set(_pressure_gauge_processes 1)
  if(DEAL_II_MPIEXEC)
    set(_pressure_gauge_mpi_args --mpiexec ${DEAL_II_MPIEXEC})
    set(_pressure_gauge_processes 2)
  endif()
  add_test(
    NAME incompressible_chns/quasi_pressure_gauge
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validate_quasi_pressure_gauge.py
      --solver $<TARGET_FILE:incompressible_chns>
      --workdir ${CMAKE_CURRENT_BINARY_DIR}/quasi_pressure_gauge
      ${_pressure_gauge_mpi_args})
  set_tests_properties(incompressible_chns/quasi_pressure_gauge
    PROPERTIES TIMEOUT 360 PROCESSORS ${_pressure_gauge_processes}
      FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
  add_test(
    NAME incompressible_chns/chns_postprocessing
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validate_chns_postprocessing.py
      --solver $<TARGET_FILE:incompressible_chns>
      --workdir ${CMAKE_CURRENT_BINARY_DIR}/chns_postprocessing)
  set_tests_properties(incompressible_chns/chns_postprocessing
    PROPERTIES TIMEOUT 600 PROCESSORS 1
      FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
  add_test(
    NAME incompressible_chns/chns_phase_energy
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validate_chns_phase_energy.py
      --solver $<TARGET_FILE:incompressible_chns>
      --workdir ${CMAKE_CURRENT_BINARY_DIR}/chns_phase_energy)
  set_tests_properties(incompressible_chns/chns_phase_energy
    PROPERTIES TIMEOUT 600 PROCESSORS 1
      FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
  add_test(
    NAME incompressible_chns/quasi_incompressible_invariants
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validate_quasi_incompressible.py
      --solver $<TARGET_FILE:incompressible_chns>
      --workdir ${CMAKE_CURRENT_BINARY_DIR}/quasi_incompressible_invariants
      --suite core)
  set_tests_properties(incompressible_chns/quasi_incompressible_invariants
    PROPERTIES TIMEOUT 600 PROCESSORS 1
      FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
  add_test(
    NAME incompressible_chns/quasi_incompressible_physics
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validate_quasi_incompressible.py
      --solver $<TARGET_FILE:incompressible_chns>
      --workdir ${CMAKE_CURRENT_BINARY_DIR}/quasi_incompressible_physics
      --suite physics)
  set_tests_properties(incompressible_chns/quasi_incompressible_physics
    PROPERTIES TIMEOUT 600 PROCESSORS 1
      FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
  add_test(
    NAME incompressible_chns/quasi_incompressible_bdf2
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validate_quasi_incompressible.py
      --solver $<TARGET_FILE:incompressible_chns>
      --workdir ${CMAKE_CURRENT_BINARY_DIR}/quasi_incompressible_bdf2
      --suite bdf2)
  set_tests_properties(incompressible_chns/quasi_incompressible_bdf2
    PROPERTIES TIMEOUT 600 PROCESSORS 1
      FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
  add_test(
    NAME incompressible_chns/quasi_incompressible_stabilized
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/validate_quasi_incompressible.py
      --solver $<TARGET_FILE:incompressible_chns>
      --workdir ${CMAKE_CURRENT_BINARY_DIR}/quasi_incompressible_stabilized
      --suite stabilized)
  set_tests_properties(incompressible_chns/quasi_incompressible_stabilized
    PROPERTIES TIMEOUT 900 PROCESSORS 1
      FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
  if(DEAL_II_MPIEXEC)
    add_test(
      NAME incompressible_chns/chns_postprocessing_mpi
      COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/validate_chns_postprocessing.py
        --solver $<TARGET_FILE:incompressible_chns>
        --workdir ${CMAKE_CURRENT_BINARY_DIR}/chns_postprocessing_mpi
        --mpiexec ${DEAL_II_MPIEXEC})
    set_tests_properties(incompressible_chns/chns_postprocessing_mpi
      PROPERTIES TIMEOUT 600 PROCESSORS 2
        FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
    add_test(
      NAME incompressible_chns/chns_phase_energy_mpi
      COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/validate_chns_phase_energy.py
        --solver $<TARGET_FILE:incompressible_chns>
        --workdir ${CMAKE_CURRENT_BINARY_DIR}/chns_phase_energy_mpi
        --mpiexec ${DEAL_II_MPIEXEC})
    set_tests_properties(incompressible_chns/chns_phase_energy_mpi
      PROPERTIES TIMEOUT 600 PROCESSORS 2
        FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
    add_test(
      NAME incompressible_chns/quasi_incompressible_mpi
      COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/validate_quasi_incompressible.py
        --solver $<TARGET_FILE:incompressible_chns>
        --workdir ${CMAKE_CURRENT_BINARY_DIR}/quasi_incompressible_mpi
        --mpiexec ${DEAL_II_MPIEXEC})
    set_tests_properties(incompressible_chns/quasi_incompressible_mpi
      PROPERTIES TIMEOUT 600 PROCESSORS 2
        FIXTURES_REQUIRED "test_dependency/incompressible_chns.executable")
  endif()
endif()
