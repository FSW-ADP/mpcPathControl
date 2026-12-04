#pragma once
#include "defines.h"

namespace MathUtils{
	inline double deg2rad(double deg) {
		return deg * (PI / 180.0);
	}

	inline double rad2deg(double rad){
		return rad * (180.0 / PI);
	}
};