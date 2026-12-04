#pragma once
#include <math.h>
#include <geometry_msgs/msg/pose.hpp>
#include <GeographicLib/Geodesic.hpp>
#include <GeographicLib/Constants.hpp>
#include <GeographicLib/LocalCartesian.hpp>
#include "defines.h"
#include "math_utils.h"

//Geoutils provides some calculations between GPS- and local Cartesian coordinates
namespace GeoUtils{
	//Calculate the euclidean distance between two local coordinates
	double get_xy_distance(double x1, double y1, double x2, double y2);

	//Calculate the euclidean distance between two local coordinates
	double get_xy_distance(geometry_msgs::msg::Point first, geometry_msgs::msg::Point second);


	//Calculate the lateral distance between two local coordinates
	float get_x_distance(const float ref_x, const float ref_y, const float calc_x, const float calc_y, const float angle);

	//Calculate the longitudinal distance between two local coordinates
	float get_y_distance(const float ref_x, const float ref_y, const float calc_x, const float calc_y, const float angle);

	//Calculate the difference between two angles
	float calc_diff_angle(float a, float b);

	//Calculate the distance between two GPS coordinates
	double get_distance_from_lat_lon(double lat1, double lon1, double lat2, double lon2);

	//Calculate the heading between two GPS coordinates
	double calculate_heading(double lat1, double lon1, double lat2, double lon2);

	//Transfer GPS coordinates to local cartesian coordinates
	geometry_msgs::msg::Point transfer_to_local_coordinates(geometry_msgs::msg::Point reference, geometry_msgs::msg::Point target);

	//Calculate the distance between two GPS coordinates (using the Geod conversion provided by the GeographicLib)
	double getDistanceGeod(double lat1, double lon1, double lat2, double lon2);

	//Calculate the heading between two GPS coordinates (using the Geod conversion provided by the GeographicLib)
	double getHeadingGeod(double lat1, double lon1, double lat2, double lon2);

	//Transfer GPS coordinates to local cartesian coordinates (using the Geod conversion provided by the GeographicLib)
	geometry_msgs::msg::Point transfer_to_local_coordinates_geod(geometry_msgs::msg::Point reference, geometry_msgs::msg::Point target);

	//Transfer GPS coordinates to local cartesian coordinates (using the Geod conversion provided by the GeographicLib)
	geometry_msgs::msg::Point transfer_to_local_coordinates_geod(geometry_msgs::msg::Point reference, geometry_msgs::msg::Point target, geometry_msgs::msg::Point origin);

	//Initialize the GPS-to-local-cartesian-projection (using the GeographicLib)
	GeographicLib::LocalCartesian* initialize_projection(geometry_msgs::msg::Point reference_gps_point);

	//Delete the GPS-to-local-cartesian-projection (using the GeographicLib)
	void delete_projection(GeographicLib::LocalCartesian* proj);

	//Perform the GPS-to-local-cartesian-projection (using the GeographicLib)
	geometry_msgs::msg::Point gps_to_local_cartesian_projection(GeographicLib::LocalCartesian* proj, double lat, double lon, double height);

	//Perform the GPS-to-local-cartesian-projection (using the GeographicLib)
	geometry_msgs::msg::Point gps_to_local_cartesian_projection(GeographicLib::LocalCartesian* proj, geometry_msgs::msg::Point point_target);

	//Perform the GPS-to-local-cartesian-projection with a new reference point (using the GeographicLib)
	geometry_msgs::msg::Point gps_to_local_cartesian_projection_reset(GeographicLib::LocalCartesian* proj, geometry_msgs::msg::Point point_ref, geometry_msgs::msg::Point point_ref_local, geometry_msgs::msg::Point point_target);

	//geometry_msgs::msg::Point moved_position = move_local_point(current_position, rad2deg(state.heading) - 90.0, -1.0); left
	//geometry_msgs::msg::Point moved_position = move_local_point(current_position, rad2deg(state.heading) - 90.0, +1.0); right
	//geometry_msgs::msg::Point moved_position = move_local_point(current_position, rad2deg(state.heading), +1.0); forwards
	//geometry_msgs::msg::Point moved_position = move_local_point(current_position, rad2deg(state.heading), -1.0); backwards
	geometry_msgs::msg::Point move_local_point(geometry_msgs::msg::Point point, double angle, double distance);
};