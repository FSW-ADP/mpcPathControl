#pragma once

#include "reference_trajectory.h"
#include <vector>
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <nav_msgs/msg/path.hpp>
#include "math_utils.h"
#include "geo_utils.h"

//The local PathHandler provides functions for handling the local path, like localization and reference trajectory generation
struct LocalPathHandler{
	int lastPose = -1;

    nav_msgs::msg::Path local_path;
    ReferenceTrajectory trajectory_ref;

    //Set the local path
	void set_path(nav_msgs::msg::Path path){
		local_path = path;
        lastPose = 0;
	}

    //Initialize the reference trajectory
    ReferenceTrajectory init_reference_trajectory(int prediction_horizon){
        trajectory_ref.x = new float[prediction_horizon];
        trajectory_ref.y = new float[prediction_horizon];
        return trajectory_ref;
    }

    //Get the reference trajectory
    ReferenceTrajectory get_reference_trajectory(){
        return trajectory_ref;
    }

    
    //getNextIndex returns the closest relevant path-index based on the current position.
    //To reduce the compute time, getNextIndex starts to traverse the path from the last used index.
    int getNextIndex(geometry_msgs::msg::Point current){
        int index = -1;
        double minDist = std::numeric_limits<double>::infinity();
        for (uint i = std::max(0, lastPose - 1); i < (int) local_path.poses.size() - 1; i++) {
            double n_x = local_path.poses[i + 1].pose.position.x - local_path.poses[i].pose.position.x;
            double n_y = local_path.poses[i + 1].pose.position.y - local_path.poses[i].pose.position.y;
            double u_lot = ((current.x - local_path.poses[i].pose.position.x) * n_x +
                            ((current.y - local_path.poses[i].pose.position.y) * n_y)) /
                           (n_x * n_x + n_y * n_y);
            u_lot = std::max(std::min(u_lot, 1.0), 0.0);

            geometry_msgs::msg::Point p_lot;
            p_lot.x = local_path.poses[i].pose.position.x + u_lot * n_x;
            p_lot.y = local_path.poses[i].pose.position.y + u_lot * n_y;

            double distanceTemp = GeoUtils::get_xy_distance(current, p_lot); 

            if (distanceTemp < minDist) {
                minDist = distanceTemp;
                index = i + 1; //i+1, because i may be behind us
            }else{
                //break;
            }
        }
        if(index != -1) {
            lastPose = index;
        }
        return index;
    }

    //Return the perpendicular foot
    geometry_msgs::msg::Point getLotPunkt(geometry_msgs::msg::Point current){
        int index = -1;
        geometry_msgs::msg::Point p_lot;
        geometry_msgs::msg::Point ret;
        double minDist = std::numeric_limits<double>::infinity();
        for (uint i = std::max(0, lastPose - 1); i < (int) local_path.poses.size() - 1; i++) {
            double n_x = local_path.poses[i + 1].pose.position.x - local_path.poses[i].pose.position.x;
            double n_y = local_path.poses[i + 1].pose.position.y - local_path.poses[i].pose.position.y;
            double u_lot = ((current.x - local_path.poses[i].pose.position.x) * n_x +
                            ((current.y - local_path.poses[i].pose.position.y) * n_y)) /
                           (n_x * n_x + n_y * n_y);
            u_lot = std::max(std::min(u_lot, 1.0), 0.0);

            p_lot.x = local_path.poses[i].pose.position.x + u_lot * n_x;
            p_lot.y = local_path.poses[i].pose.position.y + u_lot * n_y;

            double distanceTemp = GeoUtils::get_xy_distance(current, p_lot); 

            if (distanceTemp < minDist) {
                minDist = distanceTemp;
                index = i + 1; //i+1, because i may be behind us
                ret = p_lot;
            }else{
                //break;
            }
        }
        return ret;
    }

    //Get the remaining length of the local path
    double check_length(int index, double meters, geometry_msgs::msg::Point starting_point){
        double distance_sum = 0.0;
        geometry_msgs::msg::Point path_vector_test;
        for(int i = index; i < local_path.poses.size(); i++){
            //std::cout << "i: " << i <<  " size: " << local_path.poses.size() << std::endl;
            double distance = 0.0;
            if(i == index){
                path_vector_test.x = local_path.poses[i].pose.position.x - starting_point.x;
                path_vector_test.y = local_path.poses[i].pose.position.y - starting_point.y;
                distance = GeoUtils::get_xy_distance(starting_point.x, starting_point.y, 
                    local_path.poses[i].pose.position.x, local_path.poses[i].pose.position.y);
            }else{
                path_vector_test.x = local_path.poses[i].pose.position.x - local_path.poses[i - 1].pose.position.x;
                path_vector_test.y = local_path.poses[i].pose.position.y - local_path.poses[i - 1].pose.position.y;
                distance = GeoUtils::get_xy_distance(local_path.poses[i - 1].pose.position.x, local_path.poses[i - 1].pose.position.y,
                    local_path.poses[i].pose.position.x, local_path.poses[i].pose.position.y);
            }
            index = i;
            if(distance + distance_sum > meters){
                double length = sqrt(path_vector_test.x * path_vector_test.x + path_vector_test.y * path_vector_test.y);
                double rest = (distance + distance_sum) - meters;
                distance_sum += rest;
                return meters;
            }else{
                distance_sum += distance;
            }
        }
        return distance_sum;
    }

    //Used to create the reference trajectory, by concatenating different path points
    geometry_msgs::msg::Point walk_some_on_path(int &index, double meters, geometry_msgs::msg::Point starting_point){
        double distance_sum = 0.0;
        geometry_msgs::msg::Point path_vector = starting_point;
        geometry_msgs::msg::Point path_vector_test;
        int i = index;
        for(i = index; i < local_path.poses.size(); i++){
            //std::cout << "i: " << i <<  " size: " << local_path.poses.size() << std::endl;
            double distance = 0.0;
            if(i == index){
                path_vector_test.x = local_path.poses[i].pose.position.x - starting_point.x;
                path_vector_test.y = local_path.poses[i].pose.position.y - starting_point.y;
                distance = GeoUtils::get_xy_distance(starting_point.x, starting_point.y, 
                    local_path.poses[i].pose.position.x, local_path.poses[i].pose.position.y);
            }else{
                path_vector_test.x = local_path.poses[i].pose.position.x - local_path.poses[i - 1].pose.position.x;
                path_vector_test.y = local_path.poses[i].pose.position.y - local_path.poses[i - 1].pose.position.y;
                distance = GeoUtils::get_xy_distance(local_path.poses[i - 1].pose.position.x, local_path.poses[i - 1].pose.position.y,
                    local_path.poses[i].pose.position.x, local_path.poses[i].pose.position.y);
            }
            index = i;
            if(distance + distance_sum > meters){
                double length = sqrt(path_vector_test.x * path_vector_test.x + path_vector_test.y * path_vector_test.y);
                double rest = (distance + distance_sum) - meters;
                //std::cout << "length: " << length << std::endl;
                //std::cout << "rest: " << rest << std::endl;
                path_vector.x = path_vector.x + (distance - rest) * path_vector_test.x / length;
                path_vector.y = path_vector.y + (distance - rest) * path_vector_test.y / length;
                distance_sum += rest;
                break;
            }else{
                path_vector.x = path_vector.x + path_vector_test.x;
                path_vector.y = path_vector.y + path_vector_test.y;
                distance_sum += distance;
            }
        }
        return path_vector;
    }

    //Create the reference trajectory
    ReferenceTrajectory create_reference_trajectory(float delta_t, geometry_msgs::msg::Point current_position, float velocity, float prediction_horizon){
        geometry_msgs::msg::Point next_point = getLotPunkt(current_position);
        int current_index = getNextIndex(current_position);
        double x_distance = GeoUtils::get_xy_distance(next_point, current_position);
        //Referenztrajektorie = Zurückgelegter Weg bei aktueller Geschwindigkeit + X-Fehler
        double ref_distance = velocity * delta_t * prediction_horizon; //Zurückgelegter Weg
        ref_distance += x_distance;
        double target_vel = velocity;
        for(int i = 0; i < prediction_horizon; i++){
            trajectory_ref.x[i] = next_point.x;
            trajectory_ref.y[i] = next_point.y;
            next_point = walk_some_on_path(current_index, (target_vel + 0.00) * delta_t, next_point);
        }
        return trajectory_ref;
    }
};