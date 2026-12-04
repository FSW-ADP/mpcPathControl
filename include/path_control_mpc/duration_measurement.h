#pragma once

#include <sys/time.h>
#include <string>
#include <chrono>

//DurationMeasurement is used for performance analysis. 
struct DurationMeasurement{
	struct timeval tv;
	std::string type;
	unsigned long start;
	unsigned long end;
	double duration_sum = 0.0;
	int counter = 0;

	DurationMeasurement(std::string type_) : type(type_){
		
	}

	//Start a duration measurement
	void start_measurement(){
		gettimeofday(&tv,NULL);
		start = 1000000 * tv.tv_sec + tv.tv_usec;
	}

	//Stop a duration measurement
	void stop_measurement(){
		gettimeofday(&tv,NULL);
		end = 1000000 * tv.tv_sec + tv.tv_usec;
		printf("duration %s: %f \n", type.c_str(), (end - start) * 0.001);
		counter++;
		duration_sum += (end - start) * 0.001;
	}

	//Get the average duration
	double get_avg_duration(){
		if(counter == 0){
			return 0;
		}
		return duration_sum / counter;
	}

	//Get the number of measurements
	int get_counter(){
		return counter;
	}

public:
	//Get the measurement start time
	unsigned long get_start_time(){
		return start;
	}
};