#pragma once
#include <ostream>
#include <iostream>
#include "defines.h"

//General parameters used for console output
struct GeneralParameters{
	bool debug;
	bool visualize_samples;
	bool print_steering_sequence;
	bool print_local_position;
	bool print_old_and_new_steering_angle;

	friend std::ostream& operator<<(std::ostream& output, const GeneralParameters& gp){
		output << "General Parameters: " << std::endl
			<< "\t" << "Debug: " << gp.debug << std::endl
			<< "\t" << "Visualize Samples: " << gp.visualize_samples << std::endl
			<< "\t" << "Print Steering Sequence: " << gp.print_steering_sequence << std::endl
			<< "\t" << "Print Local Position: " << gp.print_local_position << std::endl
			<< "\t" << "Print old and new Steering-Angle: " << gp.print_old_and_new_steering_angle << std::endl;
		return output;
	}

	std::string get_timer_str(){
		if(visualize_samples){
			return STR_VIZ_TIMER;
		}else{
			return STR_TIMER;
		}
		return "";
	}
};