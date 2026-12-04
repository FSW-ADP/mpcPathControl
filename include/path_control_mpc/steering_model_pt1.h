#pragma once

//Steering model used to predict the steering angle movement of the vehicle
namespace MotionModels{
	class SteeringModelPT1{
	private:
	public:
		float calculate(float last_steering_angle, float target_steering_angle, float delta_t, float pt_t){
			return last_steering_angle + delta_t / (pt_t) * (1.0 * (target_steering_angle) - last_steering_angle);
		}
	};
};