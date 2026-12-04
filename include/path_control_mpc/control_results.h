#pragma once

//Control results (including x- and y-positions, best steering angle sequence, minimum costs and the ID of the best steering sequence)
struct ControlResults{
  float* host_x_matrix;
  float* host_y_matrix;
  float* host_new_steering;
  int best = -1;
  float costs;
};