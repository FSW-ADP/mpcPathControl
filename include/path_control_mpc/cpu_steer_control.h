#pragma once
#include "cost_function.h"
#include "vehicle_properties.h"
#include "single_track_model.h"
#include "steering_model_pt1.h"
#include "duration_measurement.h"

struct VehicleState;
struct ReferenceTrajectory;
struct ControlParams;
struct GeneralParameters;
struct ControlResults;

//SteerControlCPU provides a serialized implementation of the Grid-Search-Algrotihm using the single track model
class SteerControlCPU{
private:
	MotionModels::SingleTrackModel single_track_model;
	MotionModels::SteeringModelPT1 steering_model;
	CostFunction cost_func;
	
	DurationMeasurement duration_sum = DurationMeasurement("sum");

	float cost_function(bool terminal, float x_ref, float y_ref, float x, float y, float angle, float delta_diff, float phi);
public:
	SteerControlCPU(){}
	SteerControlCPU(CostFunction cost_func):cost_func(cost_func){}

	void initialize(CostFunction cost_func, VehicleProperties vehicle_properties){
		this->cost_func = cost_func;
		single_track_model.initialize(vehicle_properties);
	}

	ControlResults grid_search(VehicleState& state, ReferenceTrajectory trajectory_ref, ControlParams control_params, VehicleProperties vehicle_properties, GeneralParameters general_parameters, CostFunction cost_function);
};