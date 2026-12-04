#include "cuda_steer_control.h"
#include "vehicle_state.h"
#include "cost_function.h"
#include "control_params.h"
#include "vehicle_properties.h"
#include "reference_trajectory.h"
#include "sensor_configuration.h"
#include "general_parameters.h"
#include "control_results.h"

#include <stdio.h>
#include <cstdlib>
#include <sys/time.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <math.h>
#include <limits.h>
#include "defines.h"

//c_s: constant state variables
//current steering angle
__constant__ float c_s_steering_angle;
//last steering angle command
__constant__ float c_s_last_target_steering_angle;
//current velocity
__constant__ float c_s_velocity;
//current x-position
__constant__ float c_s_x;
//current y-position
__constant__ float c_s_y;
//current orientation
__constant__ float c_s_heading;

//c_c: constant control_parameter variables
//prediction horizon
__constant__ int c_c_prediction_horizon;
//number of trajectories per grid search iteration
__constant__ int c_c_num_samples;
//time step size
__constant__ float c_c_delta_t;
//using a constant T for the first order lag if 'true', otherwise a linearization is used
__constant__ bool c_c_const_pt;
//number of grid search steps per direction
__constant__ int c_c_grid_steps_per_direction;
//length of a control sequence
__constant__ int c_c_grid_number_control_candidates;

//c_cf: constant cost_function variables
//ANALYSIS: corrected description (see f_calc_x_costs and grid_efficient), summed over i = 1 .. N-1:
//  i <  N-1:  c_cf_a      * |lateral_error_i|^c_cf_b     //perpendicular to the reference segment
//           + c_cf_d      * |heading_error_i|            //[rad]
//  i == N-1:  c_cf_term_a * |euclidean_error_i|^c_cf_b   //lateral AND longitudinal, not lateral only
//           + c_cf_term_d * |heading_error_i|
//  every i:   c_cf_c      * |delta_i - delta_(i-1)|      //modelled steering-WHEEL deg after the lag, also at i == N-1
//Prediction step 0 is never costed.
__constant__ float c_cf_a;
__constant__ int c_cf_b;
__constant__ float c_cf_c;
__constant__ float c_cf_d;
__constant__ float c_cf_term_a;
__constant__ float c_cf_term_d;

//c_v: constant vehicle_property variables
//steering angle factor to map the steering wheel angle onto the steering angle
//ANALYSIS: every "delta" inside the kernels is a steering-WHEEL angle in degrees; the model divides by this
//factor to get the road-wheel angle. The grid itself (step sizes, delta_max) is in road-wheel degrees.
__constant__ float c_v_steering_angle_factor;
//wheel base
__constant__ float c_v_wheel_base;
//parameter "T" of the first order lag used inside the steering model
__constant__ float c_v_steering_delay_pt;

//x- and y-positions of the reference-trajectory
__constant__ float c_x_ref[1024];
__constant__ float c_y_ref[1024];

//CHANGE (2026-10-08): block index for every prediction step (copy of ControlParams::grid_block_of_step).
//Why: replaces the hard-coded equal blocks (int)(i / N * n_blocks), which made the sent command an average
//over the next 1.25 s (early turn-in, early unwinding). Constant memory, because every thread reads the
//same entry in the same step (broadcast), like c_x_ref.
__constant__ int c_c_block_of_step[1024];


/**
  * Calculates base^exp for integer variables.
  *
  *@param base: Base.
  *@param exp: Exponent.
  *@return base^exp.
  */
__device__ int f_powi(const int base, const int exp){
  int result = 1;
  for(int i = 0; i < exp; i++){
    result = result * base;
  }
  return result;
}

/**
  * Round floating point values to the first decimal place.
  * ANALYSIS: works as intended (rounds half away from zero to 0.1); 0.0 returns -0.0, which is harmless.
  *
  *@param value: Input value.
  *@return Rounded value.
  */
__host__ __device__ float f_round(float value){
  float sign = 0.0;
  if(value > 0.0){
    sign = 1.0;
  }else{
    sign = -1.0;
  }
  value = abs(value);
  int sub_value = (int) (10.0 * value);
  int dec_value = (int)((value - (float) sub_value / 10.0f) * 100.0f);
  if(dec_value >= 5){
    return sign * (value + 0.1 - (float) dec_value / 100.0f);
  }else{
    return sign * (value - (float) dec_value / 100.0f);
  }
}

/**
  * Calculate the orientation as described by the single track model.
  *
  *@param old_phi: Orientation during the last prediction step
  *@param delta: New steering angle.
  *@return New orientation, calculated by the single track model.
  */
__device__ float f_calculate_phi(const float old_phi, const float delta){
  float new_phi = old_phi;
  //The drivekit only supports steering commands with a precision of 0.1 degrees.
  //A steering angle between [-0.1,0.1] is considered as 0.0.
  //With a steering angle of 0.0 there is no change in the vehicle orientation.
  if(abs(delta) > 0.1){
    new_phi = new_phi + c_s_velocity * (c_c_delta_t / (c_v_wheel_base / (tanf(delta / c_v_steering_angle_factor * PI_DIV_180))));
  }
  return new_phi;
}

/**
  * Calculate the steering angle by using the first order lag.
  *
  *@param old_delta: steering angle during the last prediction step.
  *@param steering_value: new steering angle (control input).
  *@return new steering angle, calculated by the steering model.
  *
  * ANALYSIS: first-order lag, backward-Euler form: delta += dt/(T+dt) * (u - delta).
  * T = c_v_steering_delay_pt if c_c_const_pt, otherwise T = clamp(0.105 * v[km/h] - 2.75, 0.4, 7.75) s.
  * No dead time and no rate limit. The car is commanded with steering_angle_velocity = 400 deg/s
  * (path_control_mpc.cpp), i.e. it is rate limited, not a first-order lag. If the real wheel reaches
  * its target faster than this model says, the optimizer compensates by steering earlier than needed:
  * early turn-in (cutting) and early unwinding (drifting out at the exit).
  * Simulated (10 m/s, R = 40 m): real T = 0.5 (matches model) -> +0.50 / -0.48 m at entry / exit;
  * real T = 0.2 (faster than model) -> +0.68 / -0.69 m; real T = 0.8 (slower than model) -> +0.34 / -0.30 m.
  * A model that is slower than the car makes it worse. Measuring the real step response of the steering
  * (command step -> steering_wheel_angle) and setting T from it is the cheapest first check.
  */
__device__ float f_grid_calculate_delta(const float old_delta, const float steering_value){
  float delta = 0.0;
  if(c_c_const_pt){
    delta = old_delta + c_c_delta_t/(c_v_steering_delay_pt + c_c_delta_t) * (1.0 * (steering_value) - old_delta);
  }else{
    float lin = max(min(0.105 * abs(c_s_velocity) * 3.6 - 2.75, 7.75), 0.4);
    delta = old_delta + c_c_delta_t/(lin + c_c_delta_t) * (1.0 * (steering_value) - old_delta);
  }
  return delta;
}  

/**
  * Calculate the curve-radius the vehicle would drive with an steering-angle delta (as described by the single track model).
  *
  *@param delta: New steering angle.
  *@return Curve-radius, calculated by the single-track model.
  */
__device__ float f_calculate_r(const float delta){
  return c_v_wheel_base / (tanf(delta / c_v_steering_angle_factor * PI_DIV_180));
}

/**
  * Calculate the orientational change as described by the single track model.
  *
  *@param r: Curve-radius.
  *@return Orientational change, calculated by the single-track model.
  */
__device__ float f_calculate_delta_phi(const float r){
  return c_s_velocity * c_c_delta_t / r;
}

/**
  * Calculate the x-position as described by the single track model.
  * ANALYSIS: exact circular-arc step of the REAR AXLE (kinematic model, no tyre slip/understeer).
  * The position the node receives (fix_topic) is treated as this rear-axle point. A point ahead of the
  * rear axle reacts to steering immediately (sideways), the rear axle does not; if the measured point is
  * not the rear axle, the model under-predicts the lateral response and the controller acts too early.
  * Simulated (position 1.35 m ahead of the rear axle): +0.81 m inside at entry and +0.69 m inside on
  * average through the whole curve, exit -0.16 m: a steady inside offset, not the entry/exit pattern.
  * The "delta_phi += 2*PI" for negative values in grid_efficient is harmless (sin/cos are periodic).
  *
  *@param x0: x-position during the last prediction step.
  *@param phi: Orientation.
  *@param delta: Steering angle.
  *@param delta_phi: Orientational change.
  *@param r: Curve-radius.
  *@return New x-position, calculated by the single-track-model.
  */
__device__ float f_calculate_x(const float x0, const float phi, const float delta, const float delta_phi, const float r){
  float x = 0.0f;
  if(abs(delta) < 0.1){
    //A steering angle of 0 degree results in an enourmous radius 'r'. To avoid errors during the calculation another formula for driving straight ahead is used:
    x = x0 + c_s_velocity * c_c_delta_t * cosf(phi);
  }else{
    //Calculate the x-position as described by the single track model.
    x = x0 - r * sinf(phi) + r * sinf(phi + delta_phi);
  }
  return x;
}

/**
  * Calculate the y-position as described by the single track model.
  *
  *@param y0: y-position during the last prediction step.
  *@param phi: Orientation.
  *@param delta: Steering angle.
  *@param delta_phi: Orientational change.
  *@param r: Curve-radius.
  *@return New y-position, calculated by the single-track-model.
  */
__device__ float f_calculate_y(const float y0, const float phi, const float delta, const float delta_phi, const float r){
  float y = 0.0f;
  if(abs(delta) < 0.1){
    //A steering angle of 0 degree results in an enourmous radius 'r'. To avoid errors during the calculation another formula for driving straight ahead is used:
    y = y0 + c_s_velocity * c_c_delta_t * sinf(phi);
  }else{
    //Calculate the y-position as described by the single track model.
    y = y0 + r * cosf(phi) - r * cosf(phi + delta_phi);
  }
  return y;
}

/**
  * Calculate the euclidean distance between reference position and predicted position.
  *
  *@param ref_x: Reference x-coordinate.
  *@param ref_y: Reference y-coordinate.
  *@param x: Predicted x-coordinate.
  *@param y: Predicted y-coordinate.
  *@return Euclidean distance.
  */
  __device__ float f_get_xy_distance(const float ref_x, const float ref_y, const float x, const float y){
    return sqrt(
      (ref_x - x) * (ref_x - x) +
      (ref_y - y) * (ref_y - y)
    );
  }
  
  /**
    * Used to calculate the lateral error. To calculate the error the "normal" coordinate system is 
    * transformed (rotated) into the coordinate system of the reference trajectory.
    *
    *@param ref_x: Reference x-coordinate.
    *@param ref_y: Reference y-coordinate.
    *@param calc_x: Predicted x-coordinate.
    *@param calc_y: Predicted y-coordinate.
    *@param angle: Rotation angle.
    *@return Lateral error.
    *
    * ANALYSIS: correct. With angle = direction - PI/2 the rotated x-axis is the normal of the reference
    * segment, so this is the unsigned perpendicular distance (inside and outside cost the same).
    */
  __device__ float f_get_x_distance(const float ref_x, const float ref_y, const float calc_x, const float calc_y, const float angle){
    //x_new = x * cosf(th) + y * sinf(th)
    float new_ref_x = ref_x * cosf(angle) + ref_y * sinf(angle);
    float new_calc_x = calc_x * cosf(angle) + calc_y * sinf(angle);
    return abs(new_ref_x - new_calc_x);
  }
  
  /**
    * Used to calculate the longitudinal error. To calculate the error the "normal" coordinate system is 
    * transformed (rotated) into the coordinate system of the reference trajectory.
    *
    *@param ref_x: Reference x-coordinate.
    *@param ref_y: Reference y-coordinate.
    *@param calc_x: Predicted x-coordinate.
    *@param calc_y: Predicted y-coordinate.
    *@param angle: Rotation angle.
    *@return Longitudinal error.
    *
    * ANALYSIS: not called anywhere (and the rotation formula is not a proper rotation).
    */
  __device__ float f_get_y_distance(const float ref_x, const float ref_y, const float calc_x, const float calc_y, const float angle){
    //y_new = x * sinf(th) + y * cosf(th)
    float new_ref_y = ref_x * sinf(angle) + ref_y * cosf(angle);
    float new_calc_y = calc_x * sinf(angle) + calc_y * cosf(angle);
    return abs(new_ref_y - new_calc_y);
  }
  
  /**
   * Calculate the difference between two angles a and b.
   * The difference will be in a range of -PI to PI.
   *
   *@param a: First angle.
   *@param b: Second angle.
   *@return Result angle.
   */
  __device__ float f_calc_diff_angle(float a, float b)
  {
      float difference = b - a;
      if(difference < -PI){
        difference += 2.0f * PI;
      }
      else if(difference > PI){
        difference -= 2.0f * PI;
      }
      return difference;
  }
  
  /**
    * Calculate the costs for one prediction step by using the cost function.
    *
    *@param terminal: 'true' when used for the last prediction step 'n', otherwise 'false'
    *@param x_ref: Reference x-coordinate.
    *@param y_ref: Reference y-coordinate.
    *@param x: Predicted x-coordinate.
    *@param y: Predicted y-coordinate.
    *@param angle: Rotation angle.
    *@param delta_diff: Steering angle change.
    *@param phi: Orientation.
    *@return Costs of one prediction step.
    *
    * ANALYSIS: the terminal step uses the full Euclidean distance (f_get_xy_distance), not the lateral
    * error, so a longitudinal offset is punished there with weight c_cf_term_a.
    */
  __device__ float f_calc_x_costs(bool terminal, float x_ref, float y_ref, float x, float y, float angle, float delta_diff, float phi){
    float costs = 0.0f;
    float running_costs = 0.0f;
    if(!terminal){
      //Calculate the lateral costs for the steps 1 - N-1
      costs = c_cf_a * powf(f_get_x_distance(x_ref, y_ref, x, y, angle), c_cf_b);
    }else{
      //Calculate the lateral costs for the last step N
      costs = c_cf_term_a * powf(f_get_xy_distance(x_ref, y_ref, x, y), c_cf_b);
    }
    
    if(!terminal){
      //Calculate the orientational costs for the steps 1 - N-1
      costs += c_cf_d * abs(f_calc_diff_angle(phi, angle));
    }else{
      //Calculate the orientational costs for the last step N
      costs += c_cf_term_d * abs(f_calc_diff_angle(phi, angle));
    }
    
    //Calculate the steering change costs.
    running_costs = c_cf_c * abs(delta_diff);
    
    return costs + running_costs;
  }

/**
  * First step for calculating the steering sequence: Split the globale thread-ID into control-variation-IDs 
  *
  *@param id_to_sequence_matrix: the result matrix filled with control-variation-IDs (written into the global memory)
  *@param steps_times_2: number of grid search steps
  */
__global__ void grid_split_id_into_sequence(float* __restrict__ id_to_sequence_matrix, const int steps_times_2){
  //calculate the global thread-ID
  int id = threadIdx.x + blockDim.x * blockIdx.x;

  //check whether this thread is "active"
  //depending on the parametrization it is possible that there are a few threads left inside the last block,
  //which don't have to perform any operations as there is no data to calculate
  if(id < c_c_num_samples){
    //calculate the first control-variation-ID from the global thread-ID
    id_to_sequence_matrix[id + 0] = id / f_powi(steps_times_2, c_c_grid_number_control_candidates - 1);
    //calculate all other control-variation-IDs from the global thread-ID
    for(int i = 1; i < c_c_grid_number_control_candidates; i++){
      int result = id;
      for(int j = 0; j < i; j++){
        result = result - id_to_sequence_matrix[id + j * c_c_num_samples] * f_powi(steps_times_2, c_c_grid_number_control_candidates - j - 1);;
      }
      if(i != c_c_grid_number_control_candidates - 1){
        result = result / f_powi(steps_times_2, c_c_grid_number_control_candidates - i - 1);
      }else{
        result = result % steps_times_2;
      }
      id_to_sequence_matrix[id + i * c_c_num_samples] = result;
    }
  }
}

/**
  * Second step for calculating the steering sequence: the control-variation-IDs get mapped to steering angles
  *
  *@param start_steering_values: initial steering sequence (result of the last iteration).
  *@param id_to_sequence_matrix: control-variation-ID matrix.
  *@param new_steering_matrix: result matrix: steering sequences (written into the global memory)
  *@param steering_max: maximal steering angle.
  *@param step_size: Grid-Search step-size.
  *@param steps_times_2: Number of Grid-Search steps.
  */
__global__ void generate_grid_by_global_memory(const float* __restrict__ start_steering_values, const float* __restrict__ id_to_sequence_matrix, float* new_steering_matrix, const float steering_max, const float step_size, const int steps_times_2){
  //calculate the global thread-ID
  int id = threadIdx.x + blockDim.x * blockIdx.x;

  //check whether this thread is "active"
  if(id < c_c_num_samples){
    //ANALYSIS: the control-variation-ID runs 0 .. steps_times_2-1, so the offsets are -5 .. +4 steps
    //(asymmetric, +5 is never tested). Clamping happens in road-wheel deg, then the value is converted to
    //steering-wheel deg and rounded to 0.1.
    //calculate the steering angle:
    //start with the negative offset "- c_c_grid_steps_per_direction * step_size" and the initial sequence "start_steering_values[i]"
    //add x * step_size to the offset, where x represents the control-variation-ID: "id_to_sequence_matrix[id + i * c_c_num_samples] * step_size"
    //check whether the steering-angle stays within the valid range [-steering_max,steering_max] 
    //round to first decimal place
    new_steering_matrix[id + 0 * c_c_num_samples] = f_round(c_v_steering_angle_factor * fmaxf(fminf(- c_c_grid_steps_per_direction * step_size + start_steering_values[0] + id_to_sequence_matrix[id + 0 * c_c_num_samples] * step_size, steering_max), -steering_max));
    //repeat for all steering angles
    for(int i = 1; i < c_c_grid_number_control_candidates; i++){
      new_steering_matrix[id + i * c_c_num_samples] = f_round(c_v_steering_angle_factor * fmaxf(fminf(- c_c_grid_steps_per_direction * step_size + start_steering_values[i] + id_to_sequence_matrix[id + i * c_c_num_samples] * step_size, steering_max), -steering_max));
    }
  }
}

/**
  * Calculates the single track model and cost function. The prediction steps are stored inside GPU-registers. (efficient version)
  *
  *@param steering_matrix: Steering angle matrix.
  *@param cost_vector: Result cost-vector (written into the global memory).
  */
__global__ void grid_efficient(const float* __restrict__ steering_matrix, float* __restrict__ cost_vector){
  //calculate the global thread-ID
  int id = threadIdx.x + blockDim.x * blockIdx.x;

  //check whether thread is active
  if(id < c_c_num_samples){
    //In the first prediction step all data is loaded from the constant memory (variables starting with "c_").
    //For the first prediction step the actual vehicle state is used (position, orientation, steering angle, ...), which is stored inside the constant memory
    //Calculate the first prediction step:
    float delta = c_s_steering_angle;
    float delta_old = delta;

    //Calculate the new orientation
    float new_phi = f_calculate_phi(c_s_heading, delta);
    //Calculate the curve-radius
    float r = f_calculate_r(delta);
    //Calculate the orientational change
    float delta_phi = f_calculate_delta_phi(r);
    if(delta_phi < 0.0){
      delta_phi += PI * 2.0f;
    }
    //Calculate the new x-position
    float new_x  = f_calculate_x(c_s_x, c_s_heading, delta, delta_phi, r);
    //Calculate the new y-position
    float new_y = f_calculate_y(c_s_y, c_s_heading, delta, delta_phi, r);
    //Load the reference trajectory
    float x_ref_value = c_x_ref[0];
    float y_ref_value = c_y_ref[0];
    float x_ref_value_old = x_ref_value;
    float y_ref_value_old = y_ref_value;
    float costs = 0.0f;
    
    //ANALYSIS: timing of the loop below.
    // - Step 0 (above) keeps the MEASURED steering angle unchanged, step 1 moves towards the command sent
    //   in the previous cycle, steps >= 2 move towards the candidate of block (int)(i / N * n_blocks).
    //   With N = 100 and 4 blocks, block 0 covers steps 2..24 (1.15 s), the others 25 steps each.
    //   The command sent to the car is block 0, i.e. the best CONSTANT command for the next ~1.25 s.
    //   That value already contains part of a curve starting within 1.25 s (turn-in too early -> cutting)
    //   and part of the straight after a curve (unwinding too early -> drifting out at the exit).
    //   Measured in a closed-loop 1:1 port with a PERFECT model (plant = this model, 10 m/s, R = 40 m):
    //   +0.50 m inside at curve entry, -0.48 m outside at the exit, i.e. the reported symptom without any
    //   model error. The trace shows the mechanism: the car starts steering ~10 m (1 s) before the curve
    //   and starts unwinding ~13 m before its end.
    //   Same port, same 10^4 threads, only the block boundaries changed to steps [0,10,25,50) -> blocks of
    //   0.4 / 0.75 / 1.25 / 2.5 s: +0.06 m / -0.07 m. The command gets rougher (c = 0 does not smooth it).
    //   Too short a first block ([0,4,12,40): block 0 = steps 2..3 only) makes the command chaotic, because
    //   block 0 then hardly affects the cost. Suggested change: non-uniform block boundaries instead of
    //   (int)(i / N * n_blocks), here and in calculate_x_costs/grid_calculate_deltas, plus a small c.
    // - The position compared with c_x_ref[i] is the one after i+1 steps, while c_x_ref[i] lies
    //   i * v * delta_t along the path: the prediction is one step ahead of its reference point.
    //   For the lateral error this is negligible; in the terminal Euclidean term it is a constant offset.
    // - The heading costed at step i (new_phi) is the heading at the START of step i, not at its end.
    //Repeat all steps for the rest of the prediction horizon.
    for(int i = 1; i < c_c_prediction_horizon; i++){
      //Calculate the steering angle
      if(i == 1){
        delta = f_grid_calculate_delta(delta, c_s_last_target_steering_angle);
      }else{
        //CHANGE (2026-10-08): block from the table instead of (int)((float) i / N * n_blocks), see c_c_block_of_step.
        delta = f_grid_calculate_delta(delta, steering_matrix[id + c_c_block_of_step[i] * c_c_num_samples]);
      }
      //Calculate the curve-radius
      r = f_calculate_r(delta);
      //Calculate the oriantational change
      delta_phi = f_calculate_delta_phi(r);
      if(delta_phi < 0.0){
	      delta_phi += PI * 2.0f;
	    }
      
      //Calculate the new x-position
      new_x = f_calculate_x(new_x, new_phi, delta, delta_phi, r);
      //Calculate the new y-position
      new_y = f_calculate_y(new_y, new_phi, delta, delta_phi, r);
      //Load the reference trajectory
      x_ref_value = c_x_ref[i];
      y_ref_value = c_y_ref[i];

      //Calculate the angle for rotating the coordinate system into the coordinate system of the reference trajectory 
      float angle = atan2f(y_ref_value - y_ref_value_old, x_ref_value - x_ref_value_old) - PI_DIV_2;
      if(angle < 0.0){
        angle += PI * 2.0f;
      }
      //Calculate the costs for one prediction step
      costs += f_calc_x_costs(i == c_c_prediction_horizon - 1, x_ref_value, y_ref_value, new_x, new_y, angle, delta - delta_old, new_phi - PI_DIV_2);
      //Save the last visited point on the reference trajectory
      x_ref_value_old = x_ref_value;
      y_ref_value_old = y_ref_value;
      //Calculate the new orientation
      new_phi = f_calculate_phi(new_phi, delta);
      //Save the last steering angle (required for the first order lag calculation and for the cost function)
      delta_old = delta;
    }
    //Write the summed up costs into the global memory (at the end of the prediction!)
    cost_vector[id] = costs;
  }
}

/**
  * Calculate the minimum of the cost vector.
  *
  *@param cost_vector: Cost vector.
  *@param min_index: Trajectory-ID of the trajectory with the minimal costs (written into the global memory).
  *@param min_value: Minimal costs (written into the global memory).
  */
__global__ void get_min_costs(const float* __restrict__ cost_vector, int* __restrict__ min_index, float* __restrict__ min_value) {
  //This kernel uses the shared-memory. For each trajectory two entries are used: One entry for the costs and one for the thread-ID.
  //The kernel works with 640 thread per block. Each thread is comparing 2 values (--> resulting in 2 * 640 entries)
  __shared__ float partial_sum[640 * 2];
  __shared__ int index[640 * 2];

  //Calculate the global thread-ID. As each thread compares two values, the factor of "2" is used: The first block (the first 640 threads)
  //compares the entries 0 to 640 * 2 - 1. The second block compares the entries 640 * 2 to 640 * 4 - 1...
  int idx = (blockDim.x * blockIdx.x) * 2 + threadIdx.x;

  //Initialize the shared memory for the first 640 entries inside each block
  if(idx < c_c_num_samples){
    //Retrieve the costs from the global memory and write them into the shared memory
    partial_sum[threadIdx.x] = cost_vector[idx];
    //Write the ID into the shared memory
    index[threadIdx.x] = idx;
  }else{
    //Initialize the shared memory for non existant values (required if the last block contains more threads than required)
    partial_sum[threadIdx.x] = 999999999.0f;
    index[threadIdx.x] = 999999999;
  }

  //Initialize the shared memory for the next 640 entries inside each block
  if(idx + blockDim.x < c_c_num_samples){
    partial_sum[threadIdx.x + blockDim.x] = cost_vector[idx + blockDim.x];
    index[threadIdx.x + blockDim.x] = idx + blockDim.x;
  }else{
    partial_sum[threadIdx.x + blockDim.x] = 999999999.0f;
    index[threadIdx.x + blockDim.x] = 999999999;
  }

  //Calculate the minimum by using the offset "jump": After each iteration the offset gets reduced by half.
  //ANALYSIS: BUG. 640 is not a power of two: jump runs 640, 320, 160, 80, 40, 20, 10, 5, 2, 1.
  //After jump = 5 the slots 0..4 hold the minima; jump = 2 then compares only 0/2 and 1/3 and slot 4 is
  //dropped. Slot 4 holds every entry whose index is 4 mod 5. Because 2*steps_per_direction = 10 is a
  //multiple of 5, these are exactly the candidates whose LAST block has grid index 4 or 9: 20 % of all
  //trajectories can never be selected. Verified with a 1:1 port (unique minimum on each index: 4 and 9
  //missed, all others found). Fix: blockDim.x a power of two (e.g. 512), or handle the odd remainder.
  //Effect on the reported cutting is small (simulated: entry 0.50 m -> 0.48 m).
  //CHANGE (2026-10-08): halve the number of remaining entries rounding UP, and let only the threads that have
  //a partner compare. Why: with an odd count (5 after 640 -> ... -> 10) the old "jump /= 2" dropped one entry,
  //so 20 % of the candidates could never win. Rounding up keeps the odd entry for the next round.
  //Race-free: threads write slots < remaining - half and read slots >= half >= remaining - half.
  //Verified with a 1:1 port for blockDim 640, 512, 100, 7 and 1: the minimum is found at every position.
  //The first round is identical to the old one (1280 entries -> compare t with t + 640).
  for(int remaining = 2 * blockDim.x; remaining > 1; ){
    //The synchronisation is required as threads work on the same data inside one block. The next iteration should only start
    //once all threads are finished performing the previous iteration.
    __syncthreads();
    int half = (remaining + 1) / 2;

    //Check whether thread is active
    if(threadIdx.x < remaining - half){
      //Calculate the minimum-operation
      if(partial_sum[threadIdx.x + half] < partial_sum[threadIdx.x]){
          partial_sum[threadIdx.x] = partial_sum[threadIdx.x + half];
          index[threadIdx.x] = index[threadIdx.x + half];
      }
    }
    remaining = half;
  }

  __syncthreads();
  
  //Write the results into the global memory
  min_value[blockIdx.x] = partial_sum[0];
  min_index[blockIdx.x] = index[0];
}



/**
  * Allocate the device (GPU) memory (used by the efficient grid-search implementation)
  *
  *@param control_params: Control parameters.
  */
void SteerControl::grid_efficient_allocate_device_memory(ControlParams control_params){
  //Calculate the number of grid-search steps (number of possible control variations).
  int steps_times_2 = control_params.grid_steps_per_direction * 2;
  //For each trajectory one thread is used: (number of control-variations)^(control length)
  int num_grid_threads = pow(steps_times_2, control_params.grid_number_control_candidates);
  printf("num_threads: %d \n", num_grid_threads);
  cudaMalloc( (void**)& device_steering_init, control_params.grid_number_control_candidates * sizeof(float));
  cudaMalloc( (void**)& device_steering_matrix, num_grid_threads * control_params.grid_number_control_candidates * sizeof(float));
  cudaMalloc( (void**)& device_cost, num_grid_threads * sizeof(float));
  cudaMalloc( (void**)& device_min_index, ceil((float) num_grid_threads / 2 / 640) * sizeof(int));
  cudaMalloc( (void**)& device_min_value, ceil((float) num_grid_threads / 2 / 640) * sizeof(float));
  cudaMalloc( (void**)& device_grid_split_id_into_sequence, num_grid_threads * control_params.grid_number_control_candidates * sizeof(float));

  //Calculate the control-variation-IDs. Those IDs are fix for the whole runtime of the application and can be performed once at start up.
  dim3 dimBlock(BLOCK_SIZE, 1, 1);
  dim3 dimGrid(ceil((float) num_grid_threads / BLOCK_SIZE), 1, 1);
  grid_split_id_into_sequence<<<dimGrid, dimBlock>>>(device_grid_split_id_into_sequence, steps_times_2);
  cudaDeviceSynchronize();

  //Check for errors
  cudaError err = cudaGetLastError();
  if ( err != cudaSuccess )
  {
    printf("CUDA Error-Malloc: %s\n", cudaGetErrorString(err));
    exit(-1);
  }else{
    printf("No Malloc Errors! \n");
  }
}
  
/**
  * Copy all values which do not change during the whole application runtime to the constant memory of the GPU.
  *
  *@param vehicle_properties: Vehicle properties.
  *@param control_params: Control parameters.
  *@param cost_function: Cost function.
  */
void SteerControl::grid_copy_constant_memory(VehicleProperties vehicle_properties, ControlParams control_params, CostFunction cost_function){
  //Calculate the number of grid-search steps (number of possible control variations).
  int steps_times_2 = control_params.grid_steps_per_direction * 2;
  //For each trajectory one thread is used: (number of control-variations)^(control length)
  int num_grid_threads = pow(steps_times_2, control_params.grid_number_control_candidates);
  cudaMemcpyToSymbol(c_c_prediction_horizon, &control_params.prediction_horizon, sizeof(int));
  cudaMemcpyToSymbol(c_c_num_samples, &num_grid_threads, sizeof(int));
  cudaMemcpyToSymbol(c_c_const_pt, &control_params.const_pt_t, sizeof(bool));
  cudaMemcpyToSymbol(c_c_grid_steps_per_direction, &control_params.grid_steps_per_direction, sizeof(int));
  cudaMemcpyToSymbol(c_c_grid_number_control_candidates, &control_params.grid_number_control_candidates, sizeof(int));
  cudaMemcpyToSymbol(c_cf_a, &cost_function.a, sizeof(float));
  cudaMemcpyToSymbol(c_cf_b, &cost_function.b, sizeof(int));
  cudaMemcpyToSymbol(c_cf_c, &cost_function.c, sizeof(float));
  cudaMemcpyToSymbol(c_cf_d, &cost_function.d, sizeof(float));
  cudaMemcpyToSymbol(c_cf_term_a, &cost_function.term_a, sizeof(float));
  cudaMemcpyToSymbol(c_cf_term_d, &cost_function.term_d, sizeof(float));
  cudaMemcpyToSymbol(c_v_steering_angle_factor, &vehicle_properties.steering_angle_factor, sizeof(float));
  cudaMemcpyToSymbol(c_v_wheel_base, &vehicle_properties.wheel_base, sizeof(float));
  cudaMemcpyToSymbol(c_v_steering_delay_pt, &vehicle_properties.steering_delay_pt, sizeof(float));
  //CHANGE (2026-10-08): copy the block table once; it does not change at runtime.
  //Its size equals prediction_horizon, which build_block_table() limits to 1024 (the array size).
  cudaMemcpyToSymbol(c_c_block_of_step, control_params.grid_block_of_step.data(), control_params.grid_block_of_step.size() * sizeof(int));
}

/**
  * Efficient grid-search implementation: Returns only the best steering angle sequence as a result. 
  * All other data calculated during the prediction steps are not transferred back to the CPU.
  *
  *@param state: Current vehicle state.
  *@param trajectory_ref: Reference trajectory.
  *@param control_params: Control parameters.
  *@param vehicle_properties: Vehcile properties.
  *@param general_parameters: General parameters.
  *@param cost_function: Cost function.
  */
  //ANALYSIS: this is the controller that runs with general_parameters.visualize_samples = false
  //(timer_callback -> specific_cuda_call -> grid_search_efficient -> grid_efficient).
  ControlResults SteerControl::grid_search_efficient(VehicleState& state, ReferenceTrajectory trajectory_ref, ControlParams control_params, VehicleProperties vehicle_properties, GeneralParameters general_parameters, CostFunction cost_function, float delta_t){
    duration_sum.start_measurement();
    
    //Initialize the control results
    ControlResults ret;
    ret.host_new_steering = new float[control_params.prediction_horizon];
    for(int i = 0; i < control_params.prediction_horizon; i++){
      ret.host_new_steering[i] = 0;
    }
    ret.best = -1;
    
    //Prepare the initial steering sequence
    float* host_steering_init = state.delta_sequence;
  
    //Calculate the required number of threads: For each trajectory one thread is used.
    int steps_times_2 = control_params.grid_steps_per_direction * 2;
    int num_grid_threads = pow(steps_times_2, control_params.grid_number_control_candidates);
  
    //ANALYSIS: delta_t used to be recomputed here (low-speed rule only), while timer_callback additionally
    //shortens it when the rest of the local path is shorter than v * delta_t * N and builds the reference
    //with that shorter value: near the end of the local path the predicted car travelled further per step
    //than the reference points were spaced.
    //CHANGE (2026-10-08): delta_t is now a parameter, computed once in timer_callback (low-speed rule and
    //path-end shortening), so prediction and reference always use the same step length.

    //Load the step sizes for each iteration
    float step_sizes[control_params.grid_steps.size()];
    for(int i = 0; i < control_params.grid_steps.size(); i++){
      step_sizes[i] = control_params.grid_steps[i];
    }

    //Calculate the maximum lateral acceleration
    //ANALYSIS: this is the maximum ROAD-WHEEL angle [deg] for max_lateral_acceleration:
    //delta_max = min(atan(L * a_lat / v^2), max_steering_angle). If the full first-iteration grid does not
    //fit into [-delta_max, delta_max], the warm start of the previous cycle is discarded (reset to 0).
    float delta_max = fminf(atanf(vehicle_properties.wheel_base * control_params.max_lateral_acceleration / (state.velocity * state.velocity)) * DIV_180_PI, vehicle_properties.max_steering_angle);
    if(delta_max * 2.0 < (float) steps_times_2 * step_sizes[0]){
      for(int i = 0; i < control_params.grid_number_control_candidates; i++){
        host_steering_init[i] = 0.0;
      }
    }
  
    //Prepare the CPU memory for storing the results of the minimum operation
    float host_min_value[(int) std::ceil((float) num_grid_threads / 2 / 640)];
    int host_min_index[(int) std::ceil((float) num_grid_threads / 2 / 640)];
  
    //Copy some constant variables to the GPU
    cudaMemcpyToSymbol(c_c_delta_t, &delta_t, sizeof(float));
    cudaMemcpyToSymbol(c_s_steering_angle, &state.steering_angle, sizeof(float));
    cudaMemcpyToSymbol(c_s_last_target_steering_angle, &state.last_target_steering_angle, sizeof(float));
    cudaMemcpyToSymbol(c_s_velocity, &state.velocity, sizeof(float));
    cudaMemcpyToSymbol(c_s_heading, &state.heading, sizeof(float));
    cudaMemcpyToSymbol(c_s_x, &state.x, sizeof(float));
    cudaMemcpyToSymbol(c_s_y, &state.y, sizeof(float));
    cudaMemcpyToSymbol(c_x_ref, trajectory_ref.x, control_params.prediction_horizon * sizeof(float));
    cudaMemcpyToSymbol(c_y_ref, trajectory_ref.y, control_params.prediction_horizon * sizeof(float));
  
    //Define GPU grid- and blocksize
    dim3 dimBlock(BLOCK_SIZE, 1, 1);
    dim3 dimGrid(ceil((float) num_grid_threads / BLOCK_SIZE), 1, 1);
    
    //Perform the grid search iterations
    for(int g = 0; g < control_params.grid_steps.size(); g++){
      //Check if the iteration stays inside the valid search area:
      //Some iterations might exceed the maximum steering angle.
      //To avoid this resize the step-size or shift the initial steering sequence.
      if(delta_max * 2.0 < (float) steps_times_2 * step_sizes[g]){
        if(control_params.print_shifts){
          std::cout << "changed step_size from " << step_sizes[g] << " to " << delta_max * 2.0 / steps_times_2 << std::endl;
        }
        step_sizes[g] = delta_max * 2.0 / steps_times_2;
      }
      for(int i = 0; i < control_params.grid_number_control_candidates; i++){
        if(step_sizes[g] * control_params.grid_steps_per_direction + host_steering_init[i] > delta_max){
          if(control_params.print_shifts){
            std::cout << "shift from " << host_steering_init[i] << " ";
            host_steering_init[i] -= (step_sizes[g] * control_params.grid_steps_per_direction + host_steering_init[i] - delta_max);
            std::cout << "to " << host_steering_init[i] << std::endl;
          }else{
            host_steering_init[i] -= (step_sizes[g] * control_params.grid_steps_per_direction + host_steering_init[i] - delta_max);
          }
        }else if(step_sizes[g] * -control_params.grid_steps_per_direction + host_steering_init[i] < -delta_max){
          if(control_params.print_shifts){
            std::cout << "shift from " << host_steering_init[i] << " ";
            host_steering_init[i] -= (step_sizes[g] * -control_params.grid_steps_per_direction + host_steering_init[i] - -delta_max);
            std::cout << "to " << host_steering_init[i] << std::endl;
          }else{
            host_steering_init[i] -= (step_sizes[g] * -control_params.grid_steps_per_direction + host_steering_init[i] - -delta_max);
          }
        }
      }
      if(g < control_params.grid_steps.size() - 1 && step_sizes[g] < step_sizes[g + 1]){
        if(control_params.print_shifts){
          std::cout << "reduced step_size from " << step_sizes[g + 1] << " to " << 0.75 * step_sizes[g] << std::endl;
        }
        step_sizes[g + 1] = 0.75 * step_sizes[g];
      }
      
      float step_size = step_sizes[g];
      /*Copy START*/
      //Reuse the best steering sequence of the last iteration as an initial searching point
      cudaMemcpy(device_steering_init, host_steering_init, control_params.grid_number_control_candidates * sizeof(float), cudaMemcpyHostToDevice);
      /*Copy END*/
    
      //Check for errors
      cudaError err = cudaGetLastError();
      if ( err != cudaSuccess )
      {
        printf("CUDA Error-Memcpy: %s\n", cudaGetErrorString(err));
      }
  
      /*Calculate samples START*/
      //Calculate the steering angle matrix
      generate_grid_by_global_memory<<<dimGrid, dimBlock>>>(device_steering_init, device_grid_split_id_into_sequence, device_steering_matrix, delta_max, step_size, steps_times_2);
      cudaDeviceSynchronize();
      /*Calculate samples END*/
  
      //Check for errors
      err = cudaGetLastError();
      if ( err != cudaSuccess )
      {
        printf("CUDA Error-Samples: %s\n", cudaGetErrorString(err));
      }
  
      //Perform the predictions
      grid_efficient<<<dimGrid, dimBlock>>>(device_steering_matrix, device_cost);
      cudaDeviceSynchronize();
  
      //Calculate the minimum of the cost vector
      dim3 dimBlockScan(640);
      dim3 dimGridScan(ceil((float) num_grid_threads / 2 / 640));
      get_min_costs<<<dimGridScan, dimBlockScan>>>(device_cost, device_min_index, device_min_value);
      cudaMemcpy((void *)&host_min_value, device_min_value, ceil((float) num_grid_threads / 2 / 640) * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy((void *)&host_min_index, device_min_index, ceil((float) num_grid_threads / 2 / 640) * sizeof(int), cudaMemcpyDeviceToHost);
      cudaDeviceSynchronize();
      float min_cost = 99999999999.9f;
      
      //The minimum-kernel only reduces the large cost-vector to a small cost-vector: Calculate the minimum of the small vector on the CPU: 
      for(int i = 0; i < ceil((float) num_grid_threads / 2 / 640); i++){
        //printf("\t g: %d, host_min_value: %f, index: %d \n", g, host_min_value[i], host_min_index[i]);
        if(host_min_value[i] < min_cost){
          min_cost = host_min_value[i];
          ret.best = host_min_index[i];
        }
      }
      int id = ret.best;
  
      //Instead of copying the best steering angle sequence from the GPU to the CPU we use the thread ID to calculate the sequence CPU wise.
      //The sequence is stored column-wise in the GPU and transferring it would take much longer
      int size = control_params.grid_number_control_candidates;
      int control_sequence[size];
      control_sequence[0] = id / pow(steps_times_2, size - 1);
      for(int i = 1; i < size; i++){
        int result = id;
        for(int j = 0; j < i; j++){
          result = result - control_sequence[j] * pow(steps_times_2, size - j - 1);;
        }
        if(i != size - 1){
          result = result / pow(steps_times_2, size - i - 1);
        }else{
          result = result % steps_times_2;
        }
        control_sequence[i] = result;
      }
      float steering_angle_sequence[size];
      for(int i = 0; i < size; i++){
        steering_angle_sequence[i] = - control_params.grid_steps_per_direction * step_size + host_steering_init[i] + control_sequence[i] * step_size;
      }
  
      //Prepare the steering-sequence for the next iteration
      //CHANGE (2026-10-08): per-step command from the block table (same layout the kernel simulated).
      //Why: with non-equal blocks the old formula would show a different sequence than the one that was costed.
      for(int i = 0; i < control_params.prediction_horizon; i++){
        ret.host_new_steering[i] = f_round(vehicle_properties.steering_angle_factor *
          fmaxf(fminf(steering_angle_sequence[control_params.grid_block_of_step[i]], delta_max), -delta_max));
      }
      for(int i = 0; i < control_params.grid_number_control_candidates; i++){
        state.delta_sequence[i] = steering_angle_sequence[i]; 
        host_steering_init[i] = steering_angle_sequence[i];
      }
      state.last_costs = min_cost;
    }
    
    printf("\n");
    duration_sum.stop_measurement();
    return ret;
  }
    
  void SteerControl::start_profiler(){
    cudaProfilerStart();
  }
  
  void SteerControl::stop_profiler(){
    cudaProfilerStop();
  }











//Non-efficient grid-search implementation

/**
  * Calculate the steering angle matrix by calculating the first order lag of the control input sequence 'steering_matrix'.
  *
  *@param steering_matrix: Control input sequence.
  *@param delta_matrix: Result steering angle matrix (written into the global memory).
  *@param delta_max: Maximum steering angle.
  */
  __global__ void grid_calculate_deltas(const float* __restrict__ steering_matrix, float* __restrict__ delta_matrix, const float delta_max){
    //caluclate the global thread-ID
    int id = threadIdx.x + blockDim.x * blockIdx.x;
  
    //check whether thread is active
    if(id < c_c_num_samples){
      float delta = c_s_steering_angle;
      if(abs(delta) < 0.1){
        delta = 0.0;
      }
      delta_matrix[id] = delta;
      
      for(int i = 1; i < c_c_prediction_horizon; i++){
        if(i == 1){
          delta = f_grid_calculate_delta(delta, c_s_last_target_steering_angle);
        }else{
          //CHANGE (2026-10-08): same block table as grid_efficient, so both GPU variants use the same layout.
          delta = f_grid_calculate_delta(delta, steering_matrix[id + c_c_block_of_step[i] * c_c_num_samples]);
        }
        delta_matrix[id + i * c_c_num_samples] = delta;
      }
    }
  }
  
  /**
    * Calculate the orientation matrix (non-efficient grid-search implementation)
    *
    *@param delta_matrix: Steering matrix.
    *@param phi_matrix: Result orientation matrix (written into the global memory).
    */
  __global__ void calculate_phi(const float* __restrict__ delta_matrix, float* __restrict__ phi_matrix){
    //calculate the global thread-ID
    int id = threadIdx.x + blockDim.x * blockIdx.x;
  
    //check whether the thread is active
    if(id < c_c_num_samples){
      //calculate the orientation (as described by the single-track model)
      float delta = delta_matrix[id];
      float new_phi = f_calculate_phi(c_s_heading, delta);
      phi_matrix[id] = new_phi;
      
      for(int i = 1; i < c_c_prediction_horizon; i++){
        delta = delta_matrix[id + i * c_c_num_samples];
        new_phi = f_calculate_phi(new_phi, delta);
        phi_matrix[id + i * c_c_num_samples] = new_phi;
      }
    }
  }
  
  /**
    * Calculate the x and y matrix (non-efficient grid-search implementation)
    *
    *@param delta_matrix: Steering matrix.
    *@param phi_matrix: Orientation matrix.
    *@param x_matrix: Result x matrix (written into the global memory).
    *@param y_matrix: Result y matrix (written into the global memory).
    */
  __global__ void calculate_xy(const float* __restrict__ delta_matrix, const float* __restrict__ phi_matrix, float* __restrict__ x_matrix, float* __restrict__ y_matrix){
    //calculate the global thread-ID
    int id = threadIdx.x + blockDim.x * blockIdx.x;
    
    //check whether thread is active
    if(id < c_c_num_samples){
      //Calculate the x- and y-position as described by the single track model.
      float delta = delta_matrix[id];
      float r = f_calculate_r(delta);
      float delta_phi = f_calculate_delta_phi(r);
      float new_x  = f_calculate_x(c_s_x, c_s_heading, delta, delta_phi, r);
      float new_y = f_calculate_y(c_s_y, c_s_heading, delta, delta_phi, r);
      
      x_matrix[id] = new_x;
      y_matrix[id] = new_y;
      float x_old = new_x;
      float y_old = new_y;
      float phi_old = c_s_heading;
      
      for(int i = 1; i < c_c_prediction_horizon; i++){
        delta = delta_matrix[id + i * c_c_num_samples];
        r = f_calculate_r(delta);
        delta_phi = f_calculate_delta_phi(r);
        
        new_x  = f_calculate_x(x_old, phi_old, delta, delta_phi, r);
        new_y  = f_calculate_y(y_old, phi_old, delta, delta_phi, r);
        x_matrix[id + i * c_c_num_samples] = new_x;
        y_matrix[id + i * c_c_num_samples] = new_y;
        x_old = new_x;
        y_old = new_y;
        phi_old = phi_matrix[id + (i) * c_c_num_samples];
      }
    }
  }
  
  
  /**
    * Calculate the cost-vector (as described by the cost function).
    *
    *@param x_matrix: X matrix.
    *@param y_matrix: Y matrix.
    *@param delta_matrix: Steering angle matrix.
    *@param phi_matrix: Orientation matrix.
    *@param x_ref: x-positions of the reference trajectory.
    *@param y_ref: y-positions of the reference trajectory.
    *@param cost_vector: Result cost vector (written into the global memory).
    */
__global__ void calculate_x_costs(
    const float* __restrict__ x_matrix,
    const float* __restrict__ y_matrix,
    const float* __restrict__ delta_matrix,
    const float* __restrict__ phi_matrix,
    const float* __restrict__ x_ref,
    const float* __restrict__ y_ref,
    float* __restrict__ cost_vector,
    const float obst_x,
    const float obst_y)
{
  // calculate the global thread-ID
  int id = threadIdx.x + blockDim.x * blockIdx.x;

  // check whether thread is active
  if(id < c_c_num_samples){

    // initialize the costs
    float costs = 0.0f;
    float x_value = 0.0f;
    float y_value = 0.0f;
    float x_ref_value = 0.0f;
    float y_ref_value = 0.0f;

    x_value = x_matrix[id];
    y_value = y_matrix[id];

    // -------------------------------------------------------------------------
    // Reference trajectory:
    //
    // The vehicle reference point is the rear axle, but for the lateral
    // trajectory cost we want to evaluate a point 1.35 m further forward.
    //
    // Therefore, shift the first reference point by 1.35 m in the direction
    // of the reference trajectory.
    //
    // We determine the direction from the first two reference points.
    // -------------------------------------------------------------------------

    x_ref_value = x_ref[0];
    y_ref_value = y_ref[0];

    // Direction of the reference trajectory at the beginning
    float ref_dx = x_ref[1] - x_ref[0];
    float ref_dy = y_ref[1] - y_ref[0];
    // Normalize the direction vector
    float ref_length = sqrtf(ref_dx * ref_dx + ref_dy * ref_dy);
    if(ref_length > 1e-6f){
      ref_dx /= ref_length;
      ref_dy /= ref_length;
    }
    // Shift the reference point 1.35 m forward along the trajectory
    // ANALYSIS: this kernel only runs with visualize_samples = true; the normal controller
    // (grid_efficient) has no such offset, so this change has no effect in normal operation.
    // It also shifts the REFERENCE forward along the path instead of moving the evaluated VEHICLE point
    // forward along the vehicle heading; a shift along the path changes the lateral error only by the
    // path curvature over 1.35 m, i.e. almost nothing.
    const float REF_POINT_OFFSET = c_v_wheel_base * 0.5f;;
    x_ref_value += REF_POINT_OFFSET * ref_dx;
    y_ref_value += REF_POINT_OFFSET * ref_dy;

    // This shifted point is now the previous reference point for calculating
    // the trajectory angle in the first prediction step.
    float x_ref_value_old = x_ref_value;
    float y_ref_value_old = y_ref_value;

    // -------------------------------------------------------------------------
    // calculate the costs for each prediction step
    // -------------------------------------------------------------------------
    for(int i = 1; i < c_c_prediction_horizon; i++){

      // x- and y-positions are retrieved from the global memory
      x_value = x_matrix[id + i * c_c_num_samples];
      y_value = y_matrix[id + i * c_c_num_samples];

      // load the reference trajectory
      x_ref_value = x_ref[i];
      y_ref_value = y_ref[i];

      // Direction of the reference trajectory at the beginning
      ref_dx = x_ref[i] - x_ref[i-1];
      ref_dy = y_ref[i] - y_ref[i-1];
      // Normalize the direction vector
      ref_length = sqrtf(ref_dx * ref_dx + ref_dy * ref_dy);
      if(ref_length > 1e-6f){
        ref_dx /= ref_length;
        ref_dy /= ref_length;
      }
      // Shift the reference point 1.35 m forward along the trajectory
      x_ref_value += REF_POINT_OFFSET * ref_dx;
      y_ref_value += REF_POINT_OFFSET * ref_dy;

      // calculate the angle for rotating the (x,y-) coordinate system into
      // the coordinate system of the reference trajectory
      float angle = atan2f(
          y_ref_value - y_ref_value_old,
          x_ref_value - x_ref_value_old
      ) - PI_DIV_2;

      // calculate the costs by calling the cost function
      // orientation and steering angle are retrieved from the global memory
      costs += f_calc_x_costs(
          i == c_c_prediction_horizon - 1,
          x_ref_value,
          y_ref_value,
          x_value,
          y_value,
          angle,
          delta_matrix[id + i * c_c_num_samples]
              - delta_matrix[id + (i - 1) * c_c_num_samples],
          phi_matrix[id + i * c_c_num_samples] - PI_DIV_2
      );

      // save the last visited point on the reference trajectory
      x_ref_value_old = x_ref_value;
      y_ref_value_old = y_ref_value;
    }

    // write the summed up costs into the global memory
    cost_vector[id] = costs;
  }
}
/**
  * Allocate the device (GPU) memory (used by the inefficient grid-search implementation)
  *
  *@param control_params: Control parameters.
  */
void SteerControl::grid_allocate_device_memory(ControlParams control_params){
  //Calculate the number of grid-search steps (number of possible control variations).
  int steps_times_2 = control_params.grid_steps_per_direction * 2;
  //For each trajectory one thread is used: (number of control-variations)^(control length)
  int num_grid_threads = pow(steps_times_2, control_params.grid_number_control_candidates);
  printf("num_threads: %d \n", num_grid_threads);
  cudaMalloc( (void**)& device_steering_init, control_params.grid_number_control_candidates * sizeof(float));
  cudaMalloc( (void**)& device_steering_matrix, num_grid_threads * control_params.grid_number_control_candidates * sizeof(float));
  cudaMalloc( (void**)& device_delta_matrix, num_grid_threads * control_params.prediction_horizon * sizeof(float));
  cudaMalloc( (void**)& device_phi_matrix, num_grid_threads * control_params.prediction_horizon * sizeof(float));
  cudaMalloc( (void**)& device_x_matrix, num_grid_threads * control_params.prediction_horizon * sizeof(float));
  cudaMalloc( (void**)& device_y_matrix, num_grid_threads * control_params.prediction_horizon * sizeof(float));
  cudaMalloc( (void**)& device_x_ref, control_params.prediction_horizon * sizeof(float));
  cudaMalloc( (void**)& device_y_ref, control_params.prediction_horizon * sizeof(float));
  cudaMalloc( (void**)& device_cost, num_grid_threads * sizeof(float));
  cudaMalloc( (void**)& device_output_steering_seq, control_params.prediction_horizon * sizeof(float));
  cudaMalloc( (void**)& device_first_steering_value, ceil((float) num_grid_threads / 2 / 640) * sizeof(float));
  cudaMalloc( (void**)& device_min_index, ceil((float) num_grid_threads / 2 / 640) * sizeof(int));
  cudaMalloc( (void**)& device_min_value, ceil((float) num_grid_threads / 2 / 640) * sizeof(float));
  cudaMalloc( (void**)& device_full_costs, ceil((float) num_grid_threads / 2 / 640) * sizeof(float));
  cudaMalloc( (void**)& device_grid_split_id_into_sequence, num_grid_threads * control_params.grid_number_control_candidates * sizeof(float));

  //Calculate the control-variation-IDs. Those IDs are fix for the whole runtime of the application and can be performed once at start up.
  dim3 dimBlock(BLOCK_SIZE, 1, 1);
  dim3 dimGrid(ceil((float) num_grid_threads / BLOCK_SIZE), 1, 1);
  grid_split_id_into_sequence<<<dimGrid, dimBlock>>>(device_grid_split_id_into_sequence, steps_times_2);
  cudaDeviceSynchronize();

  //Check for errors
  cudaError err = cudaGetLastError();
  if ( err != cudaSuccess )
  {
    printf("CUDA Error-Malloc: %s\n", cudaGetErrorString(err));
    exit(-1);
  }else{
    printf("No Malloc Errors! \n");
  }
}

/**
  * Non-efficient grid-search implementation: Makes use of the global memory to store each prediction step. Can be used to visualize the results in RVIZ2.
  * Only use for logging or debugging purposes.
  *
  * ANALYSIS: this is NOT the same controller as grid_search_efficient: different cost kernel
  * (calculate_x_costs with reference offset), command not rounded to 0.1, step sizes not shrunk to
  * delta_max, warm-start shift checked against max_steering_angle instead of delta_max, and a slower
  * timer (viz_timer). Observations made with visualize_samples = true do not carry over.
  *
  *@param state: Current vehicle state.
  *@param trajectory_ref: Reference trajectory.
  *@param control_params: Control parameters.
  *@param vehicle_properties: Vehcile properties.
  *@param general_parameters: General parameters.
  *@param cost_function: Cost function.
  */
ControlResults SteerControl::grid_search(VehicleState& state, ReferenceTrajectory trajectory_ref, ControlParams control_params, VehicleProperties vehicle_properties, GeneralParameters general_parameters, CostFunction cost_function, float delta_t){
  duration_sum.start_measurement();

  //Initialize the control results
  ControlResults ret;
  ret.host_new_steering = new float[control_params.prediction_horizon];
  for(int i = 0; i < control_params.prediction_horizon; i++){
    ret.host_new_steering[i] = 0;
  }
  ret.best = -1;

  //Prepare the initial steering sequence
  float* host_steering_init = state.delta_sequence;

  //Calculate the required number of threads: For each trajectory one thread is used.
  int steps_times_2 = control_params.grid_steps_per_direction * 2;
  int num_grid_threads = pow(steps_times_2, control_params.grid_number_control_candidates);

  //CHANGE (2026-10-08): delta_t is a parameter now (same reason as in grid_search_efficient: the reference
  //trajectory is built with timer_callback's delta_t, which can be shortened near the end of the path).

  //Load the step sizes for each iteration
  float step_sizes[control_params.grid_steps.size()];
  for(int i = 0; i < control_params.grid_steps.size(); i++){
    step_sizes[i] = control_params.grid_steps[i];
  }

  //Check if all iterations stay inside the valid search area:
  //Some iterations might exceed the maximum steering angle.
  //To avoid this resize the step-size or shift the initial steering sequence.
  for(int i = 0; i < control_params.grid_number_control_candidates; i++){
    if(step_sizes[0] * control_params.grid_steps_per_direction + host_steering_init[i] > vehicle_properties.max_steering_angle){
      if(control_params.print_shifts){
        std::cout << "shift from " << host_steering_init[i] << " ";
        host_steering_init[i] -= (step_sizes[0] * control_params.grid_steps_per_direction + host_steering_init[i] - vehicle_properties.max_steering_angle);
        std::cout << "to " << host_steering_init[i] << std::endl;
      }else{
        host_steering_init[i] -= (step_sizes[0] * control_params.grid_steps_per_direction + host_steering_init[i] - vehicle_properties.max_steering_angle);
      }
    }else if(step_sizes[0] * -control_params.grid_steps_per_direction + host_steering_init[i] < -vehicle_properties.max_steering_angle){
      if(control_params.print_shifts){
        std::cout << "shift from " << host_steering_init[i] << " ";
        host_steering_init[i] -= (step_sizes[0] * -control_params.grid_steps_per_direction + host_steering_init[i] - -vehicle_properties.max_steering_angle);
        std::cout << "to " << host_steering_init[i] << std::endl;
      }else{
        host_steering_init[i] -= (step_sizes[0] * -control_params.grid_steps_per_direction + host_steering_init[i] - -vehicle_properties.max_steering_angle);
      }
    }
  }

  //Prepare the CPU memory for storing the results of the minimum operation
  float host_min_value[(int) std::ceil((float) num_grid_threads / 2 / 640)];
  int host_min_index[(int) std::ceil((float) num_grid_threads / 2 / 640)];
  
  //Copy the reference trajectory to the GPU
  duration_copy.start_measurement();
  cudaMemcpy(device_x_ref, trajectory_ref.x, control_params.prediction_horizon * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(device_y_ref, trajectory_ref.y, control_params.prediction_horizon * sizeof(float), cudaMemcpyHostToDevice);

  //Copy some constant variables to the GPU
  cudaMemcpyToSymbol(c_c_delta_t, &delta_t, sizeof(float));
  cudaMemcpyToSymbol(c_s_steering_angle, &state.steering_angle, sizeof(float));
  cudaMemcpyToSymbol(c_s_last_target_steering_angle, &state.last_target_steering_angle, sizeof(float));
  cudaMemcpyToSymbol(c_s_velocity, &state.velocity, sizeof(float));
  cudaMemcpyToSymbol(c_s_heading, &state.heading, sizeof(float));
  cudaMemcpyToSymbol(c_s_x, &state.x, sizeof(float));
  cudaMemcpyToSymbol(c_s_y, &state.y, sizeof(float));
  duration_copy.stop_measurement();

  //Define GPU grid- and blocksize
  dim3 dimBlock(BLOCK_SIZE, 1, 1);
  dim3 dimGrid(ceil((float) num_grid_threads / BLOCK_SIZE), 1, 1);
  
  //Perform all grid search iterations
  for(int g = 0; g < control_params.grid_steps.size(); g++){
    float step_size = step_sizes[g];
    /*Copy START*/
    //Reuse the best steering sequence of the last iteration as an initial searching point
    duration_copy.start_measurement();
    cudaMemcpy(device_steering_init, host_steering_init, control_params.grid_number_control_candidates * sizeof(float), cudaMemcpyHostToDevice);
    duration_copy.stop_measurement();
    /*Copy END*/
  
    //Check for errors
    cudaError err = cudaGetLastError();
    if ( err != cudaSuccess )
    {
      printf("CUDA Error-Memcpy: %s\n", cudaGetErrorString(err));
    }
    /*Calculate samples START*/
    duration_samples.start_measurement();
    //Calculate the maximum steering angle with respect to the maximum lateral acceleration
    float delta_max = fminf(atanf(vehicle_properties.wheel_base * control_params.max_lateral_acceleration / (state.velocity * state.velocity)) * DIV_180_PI, vehicle_properties.max_steering_angle);
    generate_grid_by_global_memory<<<dimGrid, dimBlock>>>(device_steering_init, device_grid_split_id_into_sequence, device_steering_matrix, delta_max, step_size, steps_times_2);
    cudaDeviceSynchronize();
    duration_samples.stop_measurement();
    /*Calculate samples END*/

    //Check for errors
    err = cudaGetLastError();
    if ( err != cudaSuccess )
    {
      printf("CUDA Error-Samples: %s\n", cudaGetErrorString(err));
    }

    /*Calculate delta START*/
    //Calculate the steering angle matrix delta
    duration_delta.start_measurement();
    grid_calculate_deltas<<<dimGrid, dimBlock>>>(device_steering_matrix, device_delta_matrix, delta_max);
    cudaDeviceSynchronize();
    duration_delta.stop_measurement();
    /*Calculate delta END*/
    err = cudaGetLastError();
    if ( err != cudaSuccess )
    {
      printf("CUDA Error-Deltas: %s\n", cudaGetErrorString(err));
    }

    /*Calculate phi START*/
    //Calculate the orientation matrix phi
    duration_phi.start_measurement();
    calculate_phi<<<dimGrid, dimBlock>>>(device_delta_matrix, device_phi_matrix);
    cudaDeviceSynchronize();
    duration_phi.stop_measurement();
    /*Calculate phi END*/

    /*Calculate xy START*/
    //Calculate the x- and y-matrix
    duration_xy.start_measurement();
    calculate_xy<<<dimGrid, dimBlock>>>(device_delta_matrix, device_phi_matrix, device_x_matrix, device_y_matrix);
    if(general_parameters.visualize_samples && g == control_params.grid_steps.size() - 1){
      float* host_x_matrix = new float[num_grid_threads * control_params.prediction_horizon];
      float* host_y_matrix = new float[num_grid_threads * control_params.prediction_horizon];
      cudaMemcpy(host_x_matrix, device_x_matrix, num_grid_threads * control_params.prediction_horizon * sizeof(float), cudaMemcpyDeviceToHost);
      cudaMemcpy(host_y_matrix, device_y_matrix, num_grid_threads * control_params.prediction_horizon * sizeof(float), cudaMemcpyDeviceToHost);
      ret.host_x_matrix = host_x_matrix;
      ret.host_y_matrix = host_y_matrix;
    }
    cudaDeviceSynchronize();
    duration_xy.stop_measurement();
    /*Calculate xy END*/

    /*Calculate costs START*/
    //Calculate the cost vector
    duration_costs.start_measurement();
    calculate_x_costs<<<dimGrid, dimBlock>>>(device_x_matrix, device_y_matrix, device_delta_matrix, device_phi_matrix, 
      device_x_ref, device_y_ref, device_cost, 257.192108, 45.487305);
    cudaDeviceSynchronize();

    //Calculate the minimum of the cost vector
    dim3 dimBlockScan(640);
    dim3 dimGridScan(ceil((float) num_grid_threads / 2 / 640));
    get_min_costs<<<dimGridScan, dimBlockScan>>>(device_cost, device_min_index, device_min_value);
    duration_cost_calc.start_measurement();
    cudaMemcpy((void *)&host_min_value, device_min_value, ceil((float) num_grid_threads / 2 / 640) * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy((void *)&host_min_index, device_min_index, ceil((float) num_grid_threads / 2 / 640) * sizeof(int), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    duration_cost_calc.stop_measurement();
    float min_cost = 99999999999.9f;
    //The minimum-kernel only reduces the large cost-vector to a small cost-vector: Calculate the minimum of the small vector on the CPU: 
    for(int i = 0; i < ceil((float) num_grid_threads / 2 / 640); i++){
      // printf("\t g: %d, host_min_value: %f, index: %d \n", g, host_min_value[i], host_min_index[i]);
      if(host_min_value[i] < min_cost){
        min_cost = host_min_value[i];
        ret.best = host_min_index[i];
      }
    }
    int id = ret.best;

    //Instead of copying the best steering angle sequence from the GPU to the CPU we use the thread ID to calculate the sequence CPU wise.
    //The sequence is stored column-wise in the GPU and transferring it would take much longer
    int size = control_params.grid_number_control_candidates;
    int control_sequence[size];
    control_sequence[0] = id / pow(steps_times_2, size - 1);
    for(int i = 1; i < size; i++){
      int result = id;
      for(int j = 0; j < i; j++){
        result = result - control_sequence[j] * pow(steps_times_2, size - j - 1);;
      }
      if(i != size - 1){
        result = result / pow(steps_times_2, size - i - 1);
      }else{
        result = result % steps_times_2;
      }
      control_sequence[i] = result;
    }
    float steering_angle_sequence[size];
    for(int i = 0; i < size; i++){
      steering_angle_sequence[i] = - control_params.grid_steps_per_direction * step_size + host_steering_init[i] + control_sequence[i] * step_size;
    }

    //Prepare the steering-sequence for the next iteration
    for(int i = 0; i < control_params.prediction_horizon; i++){
      //CHANGE (2026-10-08): per-step command from the block table (same layout the kernels simulated).
    ret.host_new_steering[i] = vehicle_properties.steering_angle_factor * 
      fmaxf(fminf(steering_angle_sequence[control_params.grid_block_of_step[i]], delta_max), -delta_max);
    }
    for(int i = 0; i < control_params.grid_number_control_candidates; i++){
      state.delta_sequence[i] = steering_angle_sequence[i]; 
      host_steering_init[i] = steering_angle_sequence[i];
    }
    state.last_costs = min_cost;
  }

  duration_costs.stop_measurement();
  
  printf("\n");
  duration_sum.stop_measurement();
  return ret;
}

void SteerControl::free_device_memory(){
  cudaFree(device_steering_init);
  cudaFree(device_steering_matrix);
  cudaFree(device_delta_matrix);
  cudaFree(device_phi_matrix);
  cudaFree(device_x_matrix);
  cudaFree(device_y_matrix);
  cudaFree(device_x_ref);
  cudaFree(device_y_ref);
  cudaFree(device_cost);
  cudaFree(device_output_steering_seq);
  cudaFree(device_first_steering_value);
  cudaFree(device_min_index);
  cudaFree(device_min_value);
  cudaFree(device_full_costs);
  cudaFree(device_new_steering);
}