#pragma once
#include "defines.h"
#include <string>
#include <iostream>
#include <ostream>
#include <chrono>
#include <vector>

//Control parameters
struct ControlParams{
	//Full explanation per value: config/params.yaml (ANALYSIS 2026-10-08).
	//The defaults below are not the ones the node uses: path_control_mpc.cpp declares its own defaults.
	//General control parameters
	bool const_pt_t = true;                 //true: constant steering lag T, false: speed-dependent T
	float max_lateral_acceleration = 7.0f;  //[m/s^2] only for delta_max = atan(L * a / v^2)
	int prediction_horizon = 256;           //number of prediction steps N (max 1024)
	float delta_t = 0.02;                   //[s] prediction step length and reference point spacing / v
	int type;                               //0: GPU grid search, 1: CPU grid search
	std::chrono::duration<double> timer_duration; //controller period (timer or viz_timer)
	int num_samples = 2560;                 //only printed and used for visualisation; GPU uses (2*steps)^blocks

	//GRID_SEARCH
	std::vector<double> grid_steps;         //[road-wheel deg] step size per search iteration
	int grid_steps_per_direction;           //grid offsets per block: -steps .. +steps-1
	int grid_number_control_candidates;     //number of piecewise-constant command blocks over the horizon
	bool print_shifts;                      //console output of grid corrections
	//CHANGE (2026-10-08): block index for every prediction step (size prediction_horizon).
	//Why: the block layout used to be hard-coded as (int)(i / N * n_blocks) in four places (equal blocks).
	//Equal 1.25 s blocks make the sent command an average over the next 1.25 s, which is what cuts the
	//curve entry and drifts out at the exit. One table, filled once at start-up from the parameter
	//"block_starts" (see path_control_mpc.cpp), lets every place use the same, configurable layout.
	std::vector<int> grid_block_of_step;

	friend std::ostream& operator<<(std::ostream& output, const ControlParams& cp){
		std::string type_specific_params = "";
		switch(cp.type){
			case GRID_SEARCH:
			case GRID_SEARCH_CPU:
				std::string steps = "[";
				for(int i = 0; i < cp.grid_steps.size(); i++){
					steps = steps + std::to_string(cp.grid_steps[i]) + ", ";
				}
				steps += "]";
				type_specific_params += std::string("\t") + std::string("Grid-Search: step sizes per iteration: ") + steps + std::string("\n");
				type_specific_params += std::string("\t") + std::string("Grid-Search: number of steps per direction: ") + std::to_string(cp.grid_steps_per_direction) + std::string("\n");
				type_specific_params += std::string("\t") + std::string("Grid-Search: number of control candidates: ") + std::to_string(cp.grid_number_control_candidates) + std::string("\n");
				type_specific_params += std::string("\t") + std::string("Grid-Search: print shifts: ") + std::to_string(cp.print_shifts) + std::string("\n");
			break;
		}

		output << "Control Parameters: " << std::endl
			<< "\t" << "Constant PT-T: " << cp.const_pt_t << std::endl
			<< "\t" << "Number of samples: " << cp.num_samples << std::endl
			<< "\t" << "Prediction Horizon: " << cp.prediction_horizon << std::endl
			<< "\t" << "Sampletime: " << cp.delta_t << std::endl
			<< "\t" << "Max Lateral Acceleration: " << cp.max_lateral_acceleration << std::endl
			<< "\t" << "Calculating Type: " << cp.type << std::endl
			<< type_specific_params;
		return output;
	}

	std::string get_type_str(){
		switch(type){
			case GRID_SEARCH:
				return STR_GRID_SEARCH;
			case GRID_SEARCH_CPU:
				return STR_GRID_SEARCH_CPU;
		}
		return "";
	}
};