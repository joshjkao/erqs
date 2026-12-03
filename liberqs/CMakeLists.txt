add_library(erqs
  src/coefficients.cpp
  src/contraction.cpp
  src/hamiltonian.cpp
  src/operations.cpp
  src/optimization.cpp
  src/quantumstate.cpp
  src/skewoperator.cpp
  src/validation.cpp
)

find_package(LAPACK REQUIRED)
target_include_directories(erqs PUBLIC include)
target_link_libraries(erqs PRIVATE LAPACK::LAPACK)
