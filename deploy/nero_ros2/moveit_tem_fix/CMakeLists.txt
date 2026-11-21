cmake_minimum_required(VERSION 3.16)
project(loom_moveit_tem_fix VERSION 2.5.10 LANGUAGES C CXX)

find_package(ament_cmake REQUIRED)
find_package(moveit_ros_planning 2.5.10 EXACT REQUIRED)
find_package(moveit_core REQUIRED)
find_package(moveit_ros_occupancy_map_monitor REQUIRED)
find_package(rclcpp REQUIRED)
find_package(pluginlib REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(tf2_eigen REQUIRED)
get_filename_component(LOOM_ROS_PREFIX "${moveit_ros_planning_DIR}/../../.." ABSOLUTE)
find_library(LOOM_PLANNING_SCENE_MONITOR moveit_planning_scene_monitor
  HINTS "${LOOM_ROS_PREFIX}/lib" REQUIRED)

# Rebuild only this ABI-compatible library against the installed Humble headers.
add_library(loom_moveit_tem_fix SHARED "${LOOM_TEM_SOURCE}")
target_compile_features(loom_moveit_tem_fix PRIVATE cxx_std_17)
target_include_directories(loom_moveit_tem_fix PRIVATE ${moveit_ros_planning_INCLUDE_DIRS})
ament_target_dependencies(loom_moveit_tem_fix
  moveit_core moveit_ros_occupancy_map_monitor rclcpp pluginlib
  std_msgs sensor_msgs moveit_msgs tf2_eigen)
target_link_libraries(loom_moveit_tem_fix ${LOOM_PLANNING_SCENE_MONITOR})
set_target_properties(loom_moveit_tem_fix PROPERTIES
  OUTPUT_NAME moveit_trajectory_execution_manager
  VERSION 2.5.10 SOVERSION 2.5.10)
install(TARGETS loom_moveit_tem_fix LIBRARY DESTINATION lib)
