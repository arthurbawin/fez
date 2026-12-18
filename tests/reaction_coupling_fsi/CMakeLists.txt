set(TEST_TARGET reaction_coupling_fsi)
set(mesh_dir "${CMAKE_CURRENT_SOURCE_DIR}/../monolithic_fsi")
file(COPY "${mesh_dir}/cylinder_2d.msh" "${mesh_dir}/cylinder_2d_coarse.msh"
          "${mesh_dir}/cylinder_3d.msh"
          DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")

deal_ii_pickup_tests()
