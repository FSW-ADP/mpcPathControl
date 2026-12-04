#pragma once
#include <iostream>
#include <ostream>

//Vehicle specific properties (like wheelbase, steering-angle-factor, ...)
struct VehicleProperties{
	//Full explanation per value: config/params.yaml (ANALYSIS 2026-10-08).
	float steering_angle_factor; //steering-wheel deg / road-wheel deg
	float steering_delay_pt;     //[s] time constant T of the first-order steering lag (const_pt_t only)
	float max_steering_angle;    //[road-wheel deg] cap of delta_max
	float wheel_base;            //[m] radius R = wheel_base / tan(delta_road); yaml key is NOT read, default 2.7

	friend std::ostream& operator<<(std::ostream& output, const VehicleProperties& vp){
		output << "Vehicle Properties: " << std::endl
			<< "\t" << "Steering Angle Factor: " << vp.steering_angle_factor << std::endl
			<< "\t" << "Steering Delay (PT): " << vp.steering_delay_pt << std::endl
			<< "\t" << "Max Steering Angle: " << vp.max_steering_angle << std::endl
			<< "\t" << "Wheel-base: " << vp.wheel_base << std::endl;
		return output;
	}
};