#pragma once
#include <iostream>
#include <ostream>

//Sensor configuration parameters
struct SensorConfiguration{
	std::string fix_topic;
	std::string heading_topic;
	std::string calculated_heading_topic;
	bool use_calculated_heading;

	friend std::ostream& operator<<(std::ostream& output, const SensorConfiguration& sc){
		output << "Sensor Configuration: " << std::endl
			<< "\t" << "Fix-Topic: " << sc.fix_topic << std::endl
			<< "\t" << "Heading-Topic: " << sc.heading_topic << std::endl
			<< "\t" << "Calculated Heading-Topic: " << sc.calculated_heading_topic << std::endl
			<< "\t" << "Use calculated Heading: " << sc.use_calculated_heading << std::endl;
		return output;
	}
};