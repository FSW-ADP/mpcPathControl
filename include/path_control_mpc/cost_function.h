#pragma once
#include <iostream>
#include <ostream>

//Cost function parameters
//Full formula: comment above c_cf_a in src/cuda_steer_control.cu and config/params.yaml.
//ANALYSIS: the formula printed by operator<< below is not exact: the terminal distance is Euclidean
//(lateral and longitudinal), and c weighs the change of the modelled steering-wheel angle per step.
struct CostFunction{
	float a;      //weight of |lateral error|^b, steps 1..N-2
	int b;        //integer exponent of the distance terms
	float c;      //weight of |delta_i - delta_(i-1)| [steering-wheel deg], all steps
	float d;      //weight of |heading error| [rad], steps 1..N-2
	float term_a; //weight of |Euclidean error|^b, last step
	float term_d; //weight of |heading error| [rad], last step

	friend std::ostream& operator<<(std::ostream& output, const CostFunction& cf){
		output << "Cost-Function: " << std::endl
			<< "\t" << "costs =  " << cf.a << " * abs(x_ref - x)^" << cf.b << " + " << cf.c << " * delta_steer" << std::endl
			<< "\t\t" << "+ " << cf.d << " * abs(phi_ref - phi)" << " + " << cf.term_d << " abs(phi_ref_n - phi_n)" << std::endl
			<< "\t\t" << "+ " << cf.term_a << " * abs(x_ref_n - x_n)^" << cf.b << std::endl;
		return output;
	}
};