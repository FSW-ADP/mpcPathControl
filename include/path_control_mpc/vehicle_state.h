#pragma once

//VehicleState stores the current vehicle state (position, orientation, ...)
struct VehicleState{
	float x;
	float y;
	float heading;
	float steering_angle;
	float last_target_steering_angle;
	float target_steering_angle;
	float velocity;
	float* delta_sequence;
	float last_costs = 999999.0;
	bool reverse_driving = false;
};