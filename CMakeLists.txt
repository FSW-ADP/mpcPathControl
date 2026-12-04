cmake_minimum_required(VERSION 3.5)
project(path_control_mpc)

# Sucht gezielt nach dem GCC 12 Compiler für CUDA
set(CUDA_HOST_COMPILER /usr/bin/gcc-12)
set(CMAKE_CUDA_HOST_COMPILER "/usr/bin/gcc-12" CACHE FILEPATH "CUDA host compiler" FORCE)
set(CUDA_HOST_COMPILER "/usr/bin/gcc-12" CACHE FILEPATH "CUDA host compiler" FORCE)

# Default to C++14
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 14)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options() #(-Wall -Wextra) #-Wpedantic)
endif()

# /usr/local/cuda points to CUDA 13 via update-alternatives, but CUDA 13 dropped
# support for sm_61 (GTX 1050 Ti, Pascal). Use CUDA 12 explicitly; override with
# --cmake-args -DCUDA_TOOLKIT_ROOT_DIR=<path> if needed.
SET(CUDA_TOOLKIT_ROOT_DIR "/usr/local/cuda-12" CACHE PATH "CUDA toolkit root")

#GeographicLib fix broken standart install path
find_package(PkgConfig REQUIRED)
# IMPORTED_TARGET keeps include dir and library from the same pkg-config
# entry; linking by bare name let a manual /usr/local install supply the
# headers while the linker picked apt's different GeographicLib version.
pkg_check_modules(GEOGRAPHICLIB REQUIRED IMPORTED_TARGET geographiclib)

# Map the PkgConfig variables so the rest of the package can use them
if(GEOGRAPHICLIB_FOUND)
    set(GeographicLib_INCLUDE_DIRS ${GEOGRAPHICLIB_INCLUDE_DIRS})
    set(GeographicLib_LIBRARIES PkgConfig::GEOGRAPHICLIB)
else()
    # Fallback to the old method just in case
    find_package(GeographicLib REQUIRED)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(gps_msgs REQUIRED)
find_package(car_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(CUDA REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_msgs REQUIRED)
find_package(tf2_ros REQUIRED)

list(APPEND CUDA_NVCC_FLAGS "-allow-unsupported-compiler")
list(APPEND CUDA_NVCC_FLAGS "--use_fast_math")

SET(CUDA_VERBOSE_BUILD ON CACHE BOOL "nvcc verbose" FORCE)
SET(LIB_TYPE STATIC)
# If MPC Node does not start it is likely that it was not compiled for the correct gpu architecture
# SET(CUDA_NVCC_FLAGS "${CUDA_NVCC_FLAGS} -arch=sm_61" CACHE STRING "nvcc flags" FORCE) # gpu arch of GTX 1050 Ti
CUDA_ADD_LIBRARY(SteerControlLib ${LIB_TYPE} src/cuda_steer_control.cu)

ament_export_libraries(SteerControlLib)

include_directories(
        include
        include/path_control_mpc
        #${GeographicLib_LIBRARIES}
        ${CUDA_INCLUDE_DIRS}
)

add_executable(path_control_mpc
        src/geo_utils.cpp
        src/single_track_model.cpp
        src/path_control_mpc.cpp
        src/cpu_steer_control.cpp
)

ament_target_dependencies(path_control_mpc
	#CUDA 
	rclcpp 
	std_msgs 
	nav_msgs 
	gps_msgs 
	sensor_msgs 
	car_msgs 
	tf2 
	tf2_msgs 
	tf2_ros
)

target_include_directories(path_control_mpc PUBLIC ${GEOGRAPHICLIB_INCLUDE_DIRS})

TARGET_LINK_LIBRARIES(path_control_mpc 
	SteerControlLib
	${CUDA_LIBRARIES} 
	${GeographicLib_LIBRARIES}
)

install(TARGETS
  path_control_mpc
  DESTINATION lib/${PROJECT_NAME}
)

# Install YAML files
install(
    DIRECTORY config
    DESTINATION share/${PROJECT_NAME}
)

ament_package()
