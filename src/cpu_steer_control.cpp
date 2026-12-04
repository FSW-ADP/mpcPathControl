#include "cpu_steer_control.h"
#include "geo_utils.h"
#include "vehicle_state.h"
#include "reference_trajectory.h"
#include "control_params.h"
#include "vehicle_properties.h"
#include "general_parameters.h"
#include "cost_function.h"
#include "control_results.h"


float SteerControlCPU::cost_function(bool terminal, float x_ref, float y_ref, float x, float y, float angle, float delta_diff, float phi){
  float costs = 0.0f;
  float running_costs = 0.0f;
  if(!terminal){
    costs = cost_func.a * powf(GeoUtils::get_x_distance(x_ref, y_ref, x, y, angle), cost_func.b);
  }else{
    costs = cost_func.term_a * powf(GeoUtils::get_xy_distance(x_ref, y_ref, x, y), cost_func.b);
  }
  
  if(!terminal){
    costs += cost_func.d * abs(GeoUtils::calc_diff_angle(phi, angle));
  }else{
    costs += cost_func.term_d * abs(GeoUtils::calc_diff_angle(phi, angle));
  }
  
  running_costs = cost_func.c * abs(delta_diff);
  
  return costs + running_costs;
}

ControlResults SteerControlCPU::grid_search(VehicleState& state, ReferenceTrajectory trajectory_ref, ControlParams control_params, VehicleProperties vehicle_properties, GeneralParameters general_parameters, CostFunction cost_function){
    duration_sum.start_measurement();
    ControlResults ret;
    ret.host_new_steering = new float[control_params.prediction_horizon];
    for(int i = 0; i < control_params.prediction_horizon; i++){
      ret.host_new_steering[i] = 0;
    }
    ret.best = -1;

    int steps_times_2 = control_params.grid_steps_per_direction * 2;
    int num_grid_threads = pow(steps_times_2, control_params.grid_number_control_candidates);

    //Check velocity: If the velocity is too small, the predicted path is too short
    //Increase delta_t for small velocities:
    float delta_t = control_params.delta_t;
    std::cout << "state.velocity: " << state.velocity << std::endl;
    if(abs(state.velocity) < 3.3){
      //normal prediction distance would be delta_t * steps *velocity (f.e. 0.02 * 256 * 8.0 = 5.12 * 8.0 = 40.96m)
      //delta_t = prediction_distance / (steps * velocity)
      float min_prediction_distance = 15.0;
      delta_t = min_prediction_distance / (control_params.prediction_horizon * abs(state.velocity));
    }

    float step_sizes[control_params.grid_steps.size()];

    for(int i = 0; i < control_params.grid_steps.size(); i++){
      step_sizes[i] = control_params.grid_steps[i];
    }

    float* host_steering_init = state.delta_sequence;;
    float delta_max = fminf(atanf(vehicle_properties.wheel_base * control_params.max_lateral_acceleration / (state.velocity * state.velocity)) * DIV_180_PI, vehicle_properties.max_steering_angle);
    if(delta_max * 2.0 < (float) steps_times_2 * step_sizes[0]){
      for(int i = 0; i < control_params.grid_number_control_candidates; i++){
        host_steering_init[i] = 0.0;
      }
    }

    float host_min_value[(int) std::ceil((float) num_grid_threads / 2 / 640)];
    int host_min_index[(int) std::ceil((float) num_grid_threads / 2 / 640)];
    
    float min_costs = std::numeric_limits<float>::infinity();

    for(int g = 0; g < control_params.grid_steps.size(); g++){
      if(delta_max * 2.0 < (float) steps_times_2 * step_sizes[g]){
        std::cout << "changed step_size from " << step_sizes[g] << " to " << delta_max * 2.0 / steps_times_2 << std::endl;
        step_sizes[g] = delta_max * 2.0 / steps_times_2;
      }
      for(int i = 0; i < control_params.grid_number_control_candidates; i++){
        if(step_sizes[g] * control_params.grid_steps_per_direction + host_steering_init[i] > delta_max){
          std::cout << "shift from " << host_steering_init[i] << " ";
          host_steering_init[i] -= (step_sizes[g] * control_params.grid_steps_per_direction + host_steering_init[i] - delta_max);
          std::cout << "to " << host_steering_init[i] << std::endl;
        }else if(step_sizes[g] * -control_params.grid_steps_per_direction + host_steering_init[i] < -delta_max){
          std::cout << "shift from " << host_steering_init[i] << " ";
          host_steering_init[i] -= (step_sizes[g] * -control_params.grid_steps_per_direction + host_steering_init[i] - -delta_max);
          std::cout << "to " << host_steering_init[i] << std::endl;
        }
      }
      if(g < control_params.grid_steps.size() - 1 && step_sizes[g] < step_sizes[g + 1]){
        std::cout << "reduced step_size from " << step_sizes[g + 1] << " to " << 0.75 * step_sizes[g] << std::endl;
        step_sizes[g + 1] = 0.75 * step_sizes[g];
      }
      
      float step_size = step_sizes[g];
    int size = control_params.grid_number_control_candidates;
    int control_sequence[size];
    float steering_angle_sequence[size];
    float best_steering_angle_sequence[size];
    for(int i = 0; i < size; i++){
      best_steering_angle_sequence[i] = host_steering_init[i];
    }

    for(int j = 0; j < control_params.num_samples; j++){
      int id = j;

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
      for(int i = 0; i < size; i++){
        steering_angle_sequence[i] = - control_params.grid_steps_per_direction * step_size + host_steering_init[i] + control_sequence[i] * step_size;
        steering_angle_sequence[i] = vehicle_properties.steering_angle_factor * fmaxf(fminf(steering_angle_sequence[i], delta_max), -delta_max);
      }
      VehicleState predicted_state = single_track_model.make_init_step(state, delta_t);
      float x_ref_value = trajectory_ref.x[0];
      float y_ref_value = trajectory_ref.y[0];
      float x_ref_value_old = x_ref_value;
      float y_ref_value_old = y_ref_value;
      float costs = 0.0f;
      float old_steering_angle = predicted_state.steering_angle;
      for(int i = 0; i < control_params.prediction_horizon; i++){
        //ANALYSIS (2026-10-08, not changed, CPU path is only used with type: 1): the index (int)(i / N) is always 0,
        //so only the first block is ever simulated; the factor "* number_control_candidates" is missing here.
        //The CPU path also does not use the block table, the min-reduction fix or the passed-in delta_t.
        float new_steering_angle = steering_model.calculate(old_steering_angle, steering_angle_sequence[(int)((float) i / control_params.prediction_horizon)], delta_t, vehicle_properties.steering_delay_pt);
        // delta = old_delta + c_c_delta_t/(c_v_steering_delay_pt + c_c_delta_t) * (1.0 * (steering_value) - old_delta);
        predicted_state = single_track_model.make_step(new_steering_angle);
        x_ref_value = trajectory_ref.x[i];
        y_ref_value = trajectory_ref.y[i];
        //float angle = atan2f(y_ref_value - y_value, x_ref_value - x_value);
        float angle = atan2f(y_ref_value - y_ref_value_old, x_ref_value - x_ref_value_old) - PI_DIV_2;
        if(angle < 0.0){
          angle += PI * 2.0f;
        }
        costs += this->cost_function(i == control_params.prediction_horizon - 1, x_ref_value, y_ref_value, predicted_state.x, predicted_state.y, angle, predicted_state.steering_angle - old_steering_angle, predicted_state.heading - PI_DIV_2);
        x_ref_value_old = x_ref_value;
        y_ref_value_old = y_ref_value;

        old_steering_angle = predicted_state.steering_angle;
      }
      if(costs < min_costs){
        min_costs = costs;
        for(int i = 0; i < control_params.prediction_horizon; i++){
            ret.host_new_steering[i] = (fmaxf(fminf(steering_angle_sequence[(int)((float)i / control_params.prediction_horizon * control_params.grid_number_control_candidates)],  vehicle_properties.steering_angle_factor * delta_max), vehicle_properties.steering_angle_factor * -delta_max));
        }
        for(int i = 0; i < control_params.grid_number_control_candidates; i++){
          best_steering_angle_sequence[i] = steering_angle_sequence[i] / vehicle_properties.steering_angle_factor;
        }
      }
    }
    for(int i = 0; i < control_params.grid_number_control_candidates; i++){
      state.delta_sequence[i] = best_steering_angle_sequence[i]; 
      host_steering_init[i] = best_steering_angle_sequence[i];
    }
  }
  
  printf("\n");
  duration_sum.stop_measurement();
  std::cout << "avg_duration: " << duration_sum.get_avg_duration() << std::endl;;
  std::cout << "counter: " << duration_sum.get_counter() << std::endl;
  return ret;
}