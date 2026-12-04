#include "single_track_model.h"
#include <math.h>
#include "defines.h"
#include "vehicle_state.h"
#include "vehicle_properties.h"

void MotionModels::SingleTrackModel::initialize(VehicleProperties vehicle_properties){
	this->wheel_base = vehicle_properties.wheel_base;
	this->steering_angle_factor = vehicle_properties.steering_angle_factor;
}

float MotionModels::SingleTrackModel::f_calculate_phi(const float old_phi, const float delta){
	float new_phi = old_phi;
	if(abs(delta) > 0.1){
		new_phi = new_phi + velocity * (delta_t / (wheel_base / (tanf(delta / steering_angle_factor * PI_DIV_180))));
	}
	return new_phi;
}

float MotionModels::SingleTrackModel::f_calculate_r(const float delta){
	return wheel_base / (tanf(delta / steering_angle_factor * PI_DIV_180));
}

float MotionModels::SingleTrackModel::f_calculate_delta_phi(const float r){
	return velocity * delta_t / r;
}

float MotionModels::SingleTrackModel::f_calculate_x(const float x0, const float phi, const float delta, const float delta_phi, const float r){
	float x = 0.0f;
	if(abs(delta) < 0.1){
		x = x0 + velocity * delta_t * cosf(phi);
	}else{
		x = x0 - r * sinf(phi) + r * sinf(phi + delta_phi);
	}
	return x;
}

float MotionModels::SingleTrackModel::f_calculate_y(const float y0, const float phi, const float delta, const float delta_phi, const float r){
	float y = 0.0f;
	if(abs(delta) < 0.1){
		y = y0 + velocity * delta_t * sinf(phi);
	}else{
		y = y0 + r * cosf(phi) - r * cosf(phi + delta_phi);
	}
	return y;
}

VehicleState MotionModels::SingleTrackModel::make_init_step(VehicleState state, float delta_t){
	this->velocity = state.velocity;
	this->delta_t = delta_t;

	vehicle_state.steering_angle = state.steering_angle;
	vehicle_state.heading = f_calculate_phi(state.heading, vehicle_state.steering_angle);
	float r = f_calculate_r(vehicle_state.steering_angle);
	float delta_phi = f_calculate_delta_phi(r);
	if(delta_phi < 0.0){
		delta_phi += PI * 2.0f;
	}
	vehicle_state.x  = f_calculate_x(state.x, state.heading, vehicle_state.steering_angle, delta_phi, r);
	vehicle_state.y = f_calculate_y(state.y, state.heading, vehicle_state.steering_angle, delta_phi, r);
	return vehicle_state;
}


VehicleState MotionModels::SingleTrackModel::make_step(float steering_angle){
	vehicle_state.steering_angle = steering_angle;
	
	float r = f_calculate_r(vehicle_state.steering_angle);
	float delta_phi = f_calculate_delta_phi(r);
	if(delta_phi < 0.0){
		delta_phi += PI * 2.0f;
	}
	
	vehicle_state.x = f_calculate_x(vehicle_state.x, vehicle_state.heading, vehicle_state.steering_angle, delta_phi, r);
	vehicle_state.y = f_calculate_y(vehicle_state.y, vehicle_state.heading, vehicle_state.steering_angle, delta_phi, r);
	
	vehicle_state.heading = f_calculate_phi(vehicle_state.heading, vehicle_state.steering_angle);
	return vehicle_state;	
}