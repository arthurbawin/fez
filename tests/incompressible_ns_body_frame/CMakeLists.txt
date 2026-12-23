set(TEST_TARGET incompressible_ns_body_frame)

string(TOLOWER ${CMAKE_BUILD_TYPE} _build_type)

file(COPY ../incompressible_ns/cylinder_2d.msh
     DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")

deal_ii_pickup_tests()
