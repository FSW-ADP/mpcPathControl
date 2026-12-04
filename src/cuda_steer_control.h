#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <sys/time.h>
#include <string>
#include <iostream>
#include <ostream>
#include <chrono>
#include <vector>
#include "defines.h"
#include "duration_measurement.h"

struct VehicleState;
struct CostFunction;
struct ControlParams;
struct VehicleProperties;
struct ReferenceTrajectory;
struct SensorConfiguration;
struct GeneralParameters;
struct ControlResults;

class SteerControl{
	//GPU memories
	float *device_steering_init;
	float *device_steering_matrix;
	float *device_delta_matrix;
	float *device_phi_matrix;
	float *device_x_matrix;
	float *device_y_matrix;
	float *device_x_ref;
	float *device_y_ref;
	float *device_cost;
	float *device_output_steering_seq;
	float *device_first_steering_value;
	int* device_min_index;
	float* device_min_value;
	float* device_full_costs;
	float* device_new_steering;
	float* device_grid_split_id_into_sequence;

	//Duration measurements (used for performance analysations)
	DurationMeasurement duration_copy = DurationMeasurement("copy");
	DurationMeasurement duration_samples = DurationMeasurement("samples");
	DurationMeasurement duration_delta = DurationMeasurement("delta");
	DurationMeasurement duration_phi = DurationMeasurement("phi");
	DurationMeasurement duration_xy = DurationMeasurement("xy");
	DurationMeasurement duration_costs = DurationMeasurement("costs");
	DurationMeasurement duration_cost_calc = DurationMeasurement("cost_calc");
	DurationMeasurement duration_sum = DurationMeasurement("sum");
public:
	
	//Optimization algorithms
	//CHANGE (2026-10-08): delta_t is passed in, so prediction and reference trajectory use the same step length.
	ControlResults grid_search(VehicleState& state, ReferenceTrajectory trajectory_ref, ControlParams control_params, VehicleProperties vehicle_properties, GeneralParameters general_parameters, CostFunction cost_function, float delta_t);
	ControlResults grid_search_efficient(VehicleState& state, ReferenceTrajectory trajectory_ref, ControlParams control_params, VehicleProperties vehicle_properties, GeneralParameters general_parameters, CostFunction cost_function, float delta_t);

	//Allocate/Delete GPU memory
	void grid_allocate_device_memory(ControlParams control_params);
	void grid_efficient_allocate_device_memory(ControlParams control_params);
	void free_device_memory();
	
	//Copy constant memory
	void grid_copy_constant_memory(VehicleProperties vehicle_properties, ControlParams control_params, CostFunction cost_function);
	
	//Start stop NVIDIA visual profiler
	void start_profiler();
	void stop_profiler();
};
