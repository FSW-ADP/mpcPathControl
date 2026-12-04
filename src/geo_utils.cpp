#include "geo_utils.h"
#include <math.h>
#include <geometry_msgs/msg/pose.hpp>
#include <GeographicLib/Geodesic.hpp>
#include <GeographicLib/Constants.hpp>
#include <GeographicLib/LocalCartesian.hpp>
#include "defines.h"
#include "math_utils.h"

double GeoUtils::get_xy_distance(double x1, double y1, double x2, double y2){
	return sqrt(
		(x1 - x2) * (x1 - x2) +
		(y1 - y2) * (y1 - y2)
	);
}

double GeoUtils::get_xy_distance(geometry_msgs::msg::Point first, geometry_msgs::msg::Point second){
	return sqrt(
		(first.x - second.x) * (first.x - second.x) +
		(first.y - second.y) * (first.y - second.y)
	);
}

float GeoUtils::get_x_distance(const float ref_x, const float ref_y, const float calc_x, const float calc_y, const float angle){
	//x_new = x * cosf(th) + y * sinf(th)
	float new_ref_x = ref_x * cosf(angle) + ref_y * sinf(angle);
	float new_calc_x = calc_x * cosf(angle) + calc_y * sinf(angle);
	return abs(new_ref_x - new_calc_x);
}


float GeoUtils::get_y_distance(const float ref_x, const float ref_y, const float calc_x, const float calc_y, const float angle){
	//y_new = x * sinf(th) + y * cosf(th)
	float new_ref_y = ref_x * sinf(angle) + ref_y * cosf(angle);
	float new_calc_y = calc_x * sinf(angle) + calc_y * cosf(angle);
	return abs(new_ref_y - new_calc_y);
}

float GeoUtils::calc_diff_angle(float a, float b)
{
	float difference = b - a;
	if(difference < -PI){
	difference += 2.0f * PI;
	}
	else if(difference > PI){
	difference -= 2.0f * PI;
	}
	return difference;
}

double GeoUtils::get_distance_from_lat_lon(double lat1, double lon1, double lat2, double lon2) {
	double R = 6371; // Radius of the earth in km
	double dLat = MathUtils::deg2rad(lat2 - lat1);
	double dLon = MathUtils::deg2rad(lon2 - lon1); 
	double a = sin(dLat / 2.0) * sin(dLat / 2.0) + cos(MathUtils::deg2rad(lat1)) * cos(MathUtils::deg2rad(lat2)) * 
		sin(dLon / 2.0) * sin(dLon / 2.0); 
	double c = 2.0 * atan2(sqrt(a), sqrt(1.0 - a)); 
	double d = R * c * 1000.0; // Distance in m
	return d;
}

double GeoUtils::calculate_heading(double lat1, double lon1, double lat2, double lon2){
	double y = sin(MathUtils::deg2rad(lon2 - lon1)) * cos(MathUtils::deg2rad(lat2));
	double x = cos(MathUtils::deg2rad(lat1)) * sin(MathUtils::deg2rad(lat2)) - sin(MathUtils::deg2rad(lat1)) * cos(MathUtils::deg2rad(lat2)) * cos(MathUtils::deg2rad(lon2 - lon1));
	double head = atan2(x, y);
	head = MathUtils::rad2deg(head);
	if(head < 0){
		head += 360;
	}	
	head = std::fmod(head, 360.0);
	return head;
}

geometry_msgs::msg::Point GeoUtils::transfer_to_local_coordinates(geometry_msgs::msg::Point reference, geometry_msgs::msg::Point target){
	double headingDirection = GeoUtils::calculate_heading(target.y, target.x, reference.y, reference.x);
	headingDirection = headingDirection -180.0;
	if(headingDirection < 0.0){
		headingDirection += 360;
	}	
	headingDirection = std::fmod(headingDirection, 360.0);
	double length = GeoUtils::get_distance_from_lat_lon(reference.y, reference.x, target.y, target.x);
	geometry_msgs::msg::Point new_point;
	new_point.x = 0.0 + length * cos(MathUtils::deg2rad(headingDirection)); // reference.x is coordinate origin (0)
	new_point.y = 0.0 + length * sin(MathUtils::deg2rad(headingDirection)); // reference.y is coordinate origin (0)
	return new_point;
}

double GeoUtils::getDistanceGeod(double lat1, double lon1, double lat2, double lon2){
	GeographicLib::Geodesic geod(GeographicLib::Constants::WGS84_a(), GeographicLib::Constants::WGS84_f());
	double distance = 0.0;
	geod.Inverse(lat1, lon1, lat2, lon2, distance);
	return distance;
}

double GeoUtils::getHeadingGeod(double lat1, double lon1, double lat2, double lon2){
	GeographicLib::Geodesic geod(GeographicLib::Constants::WGS84_a(), GeographicLib::Constants::WGS84_f());
	double distance = 0.0;
	double heading = 0.0;
	double notUsedHeading = 0.0;
	geod.Inverse(lat1, lon1, lat2, lon2, distance, notUsedHeading, heading);
	heading = 90.0 - heading;
	if(heading < 0){
		heading += 360;
	}	
	return heading;
}

geometry_msgs::msg::Point GeoUtils::transfer_to_local_coordinates_geod(geometry_msgs::msg::Point reference, geometry_msgs::msg::Point target){
	double length = GeoUtils::getDistanceGeod(reference.y, reference.x, target.y, target.x);
	double headingDirection = GeoUtils::getHeadingGeod(reference.y, reference.x, target.y, target.x);
	geometry_msgs::msg::Point new_point;
	new_point.x = 0.0 + length * cos(MathUtils::deg2rad(headingDirection)); // reference.x is coordinate origin (0)
	new_point.y = 0.0 + length * sin(MathUtils::deg2rad(headingDirection)); // reference.y is coordinate origin (0)
	return new_point;
}

geometry_msgs::msg::Point GeoUtils::transfer_to_local_coordinates_geod(geometry_msgs::msg::Point reference, geometry_msgs::msg::Point target, geometry_msgs::msg::Point origin){
	double length = GeoUtils::getDistanceGeod(reference.y, reference.x, target.y, target.x);
	double headingDirection = GeoUtils::getHeadingGeod(reference.y, reference.x, target.y, target.x);
	geometry_msgs::msg::Point new_point;
	new_point.x = origin.x + length * cos(MathUtils::deg2rad(headingDirection)); // reference.x is coordinate origin (0)
	new_point.y = origin.y + length * sin(MathUtils::deg2rad(headingDirection)); // reference.y is coordinate origin (0)
	return new_point;
}

GeographicLib::LocalCartesian* GeoUtils::initialize_projection(geometry_msgs::msg::Point reference_gps_point){
	GeographicLib::Geocentric earth(GeographicLib::Constants::WGS84_a(), GeographicLib::Constants::WGS84_f());
	GeographicLib::LocalCartesian* proj = new GeographicLib::LocalCartesian(reference_gps_point.y, reference_gps_point.x, reference_gps_point.z, earth);
	return proj;
}

void GeoUtils::delete_projection(GeographicLib::LocalCartesian* proj){
	if(proj != nullptr){
		delete proj;
	}
}

geometry_msgs::msg::Point GeoUtils::gps_to_local_cartesian_projection(GeographicLib::LocalCartesian* proj, double lat, double lon, double height){
	geometry_msgs::msg::Point point;
	proj->Forward(lat, lon, height, point.x, point.y, point.z);
	return point;
}

geometry_msgs::msg::Point GeoUtils::gps_to_local_cartesian_projection(GeographicLib::LocalCartesian* proj, geometry_msgs::msg::Point point_target){
	geometry_msgs::msg::Point point;
	proj->Forward(point_target.y, point_target.x, point_target.z, point.x, point.y, point.z);
	return point;
}

geometry_msgs::msg::Point GeoUtils::gps_to_local_cartesian_projection_reset(GeographicLib::LocalCartesian* proj, geometry_msgs::msg::Point point_ref, geometry_msgs::msg::Point point_ref_local, geometry_msgs::msg::Point point_target){
	geometry_msgs::msg::Point point;
	proj->Reset(point_ref.y, point_ref.x, point_ref.z);
	proj->Forward(point_target.y, point_target.x, point_target.z, point.x, point.y, point.z);
	point.x += point_ref_local.x;
	point.y += point_ref_local.y;
	return point;
}

geometry_msgs::msg::Point GeoUtils::move_local_point(geometry_msgs::msg::Point point, double angle, double distance){
	geometry_msgs::msg::Point moved_point;
	moved_point.x = point.x + distance * cos(MathUtils::deg2rad(angle));
	moved_point.y = point.y + distance * sin(MathUtils::deg2rad(angle));
	return moved_point;
}