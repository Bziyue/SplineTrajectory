foreach(name cubic_minco quintic_minco septic_minco min_jerk min_snap)
    spline_executable(benchmark_${name} kernels/benchmark_${name}.cpp)
endforeach()
foreach(name convex_hull_basis optimizer kernel sampling)
    spline_executable(benchmark_${name} benchmark_${name}.cpp)
endforeach()
target_compile_definitions(benchmark_sampling PRIVATE BENCH_COMBINED BENCH_SAMPLER)
add_subdirectory(planners)

# Keep the original septic and optimizer executables available to existing scripts.
spline_executable(benchmark_kernel_cubic benchmark_kernel.cpp)
target_compile_definitions(benchmark_kernel_cubic PRIVATE BENCH_DEGREE=3)
spline_executable(benchmark_kernel_quintic benchmark_kernel.cpp)
target_compile_definitions(benchmark_kernel_quintic PRIVATE BENCH_DEGREE=5)
spline_executable(benchmark_optimizer_position benchmark_optimizer.cpp)
target_compile_definitions(benchmark_optimizer_position PRIVATE BENCH_DERIVATIVE_ORDER=0)

# A timing comparison is meaningful only for matching toolchains and targets.
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/benchmark-build-$<CONFIG>.txt" CONTENT
"compiler=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}
eigen=${Eigen3_VERSION}
build=$<CONFIG>
native=${SPLINE_NATIVE_ARCH}
flags=${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE}
options=$<JOIN:$<TARGET_PROPERTY:benchmark_kernel,COMPILE_OPTIONS>, >
")

if(BUILD_TESTING)
    add_test(NAME performance_comparator COMMAND ${SPLINE_PYTHON_EXECUTABLE}
        -B ${CMAKE_CURRENT_SOURCE_DIR}/test_performance.py)
    set_tests_properties(performance_comparator PROPERTIES LABELS "benchmarks")
endif()
