#pragma once
#include <math.h>
#include "defines.h"
#include "vehicle_state.h"
#include "vehicle_properties.h"

//Single track model used to predict the vehicles movement
namespace MotionModels{
	class SingleTrackModel{
		float velocity;
		float delta_t;
		float wheel_base;
		float steering_angle_factor;
		VehicleState vehicle_state;
	public:
		SingleTrackModel(){

		}

		SingleTrackModel(VehicleProperties vehicle_properties):wheel_base(vehicle_properties.wheel_base), steering_angle_factor(vehicle_properties.steering_angle_factor){

		}

		void initialize(VehicleProperties vehicle_properties);

		//Initial prediction step 0
		VehicleState make_init_step(VehicleState state, float delta_t);

		//Prediction steps 1 to N-1
		VehicleState make_step(float steering_angle);

	private:

		float f_calculate_phi(const float old_phi, const float delta);

		float f_calculate_r(const float delta);

		float f_calculate_delta_phi(const float r);

		float f_calculate_x(const float x0, const float phi, const float delta, const float delta_phi, const float r);

		float f_calculate_y(const float y0, const float phi, const float delta, const float delta_phi, const float r);
	};
};