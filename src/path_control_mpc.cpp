#include "cuda_steer_control.h"
#include "vehicle_state.h"
#include "cost_function.h"
#include "control_params.h"
#include "vehicle_properties.h"
#include "reference_trajectory.h"
#include "sensor_configuration.h"
#include "general_parameters.h"
#include "control_results.h"
#include "local_path_handler.h"
#include "cpu_steer_control.h"

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/path.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/point.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/bool.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <gps_msgs/msg/gps_fix.hpp>
#include <car_msgs/msg/vehicle_state_stamped.hpp>
#include <car_msgs/msg/steering_cmd_stamped.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2/LinearMath/Quaternion.h>
#include <GeographicLib/LocalCartesian.hpp>
#include <iostream>
#include <fstream>
#include <chrono>
#include <math.h>
#include <stdexcept> //CHANGE (2026-10-08): std::runtime_error for invalid block_starts / prediction_horizon
#include "math_utils.h"
#include "defines.h"

using std::placeholders::_1;
using namespace std::chrono_literals;

class PathControlMPC : public rclcpp::Node
{
    //Properties and parameters
    VehicleProperties vehicle_properties;
    SensorConfiguration sensor_config;
    ControlParams control_params;
    GeneralParameters general_params;
    CostFunction cost_function;
    VehicleState state;

    //SteerControl: Used to calculate the control input (GPU and CPU implementations of Grid-Search and other optimization algotirhms)
    SteerControl steerControl;
    SteerControlCPU steerControlCPU;

    //Local path handler: Used to calculate the reference trajectory and localize the vehicle on the local path.
    LocalPathHandler path_handler;

    //Publishers
    //Steering command publisher
    rclcpp::Publisher<car_msgs::msg::SteeringCMDStamped>::SharedPtr steering_cmd_publisher;
    //Publishers used for visualization
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_pub;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_result;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_ref_pub;
    rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr path_publisher;
    //Publishers used for error tracking
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr error_pub;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr max_error_pub;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr avg_error_pub;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr steering_error_pub;

    //Validation and error parameters
    int error_count = 0;
    double avg_error = 0.0;
    double max_error = 0.0;
    double delta_validation = 0.0;

    //Subscribers
    rclcpp::Subscription<geometry_msgs::msg::PointStamped>::SharedPtr local_position_sub;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr heading_sub;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr calculated_heading_sub;
    rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr path_subscriber;
    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr gps_velocity_sub;
    rclcpp::Subscription<car_msgs::msg::VehicleStateStamped>::SharedPtr vehicle_state_sub;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr profiler_sub;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr reverse_sub;

    //The first time the path callback is called, the callback timer for the steering angle calculation has to be started. Therefore the following parameters are required.
    bool first_path_callback = true;
    bool local_position_received = false;

    //If GPS velocity is available, the gps velocity is used. Otherwise the velocity is calculated by using the wheel encodes.
    bool gps_velocity = false;

    //Current vehicle position
    geometry_msgs::msg::Point current_position;

    //Used to visualize the local path
    nav_msgs::msg::Path viz_path;

    //Initialize the reference trajectory, allocate the GPU memory and copy data to the constant memory
    void specific_init(){
        path_handler.init_reference_trajectory(control_params.prediction_horizon);

        switch(control_params.type){
            case GRID_SEARCH:
                steerControl.grid_copy_constant_memory(vehicle_properties, control_params, cost_function);
                if(general_params.visualize_samples){
                    steerControl.grid_allocate_device_memory(control_params);
                }else{
                    steerControl.grid_efficient_allocate_device_memory(control_params);
                }
                state.delta_sequence = new float[control_params.grid_number_control_candidates];
                for(int i = 0; i < control_params.grid_number_control_candidates; i++){
                    state.delta_sequence[i] = 0.0f;
                }
            break;
            case GRID_SEARCH_CPU:
                steerControlCPU.initialize(cost_function, vehicle_properties);
                state.delta_sequence = new float[control_params.grid_number_control_candidates];
                for(int i = 0; i < control_params.grid_number_control_candidates; i++){
                    state.delta_sequence[i] = 0.0f;
                }
            break;
        }
    }

    /**
    * Calculate the steering angle (used to visualize the best trajectory)
    *
    *@param delta_new: Target steering angle.
    *@param delta_t: Timestep size.
    *@param delta_max: Maximum steering angle.
    *@param sequence: Steering angle sequence.
    *@param i: Current steering angle ID.
    */
    double specific_steering_delta_calculation(double delta_new, double delta_t, double delta_max, float* sequence, int i){
        switch(control_params.type){
            case GRID_SEARCH:
                if(control_params.const_pt_t){
                    if(i == 1){
                        delta_new = delta_new + delta_t/(vehicle_properties.steering_delay_pt + delta_t) * (1.0 * (state.last_target_steering_angle) - delta_new);
                    }else{
                        delta_new = delta_new + delta_t/(vehicle_properties.steering_delay_pt + delta_t) * (1.0 * (sequence[i]) - delta_new);
                    }
                }else{
                    if(i == 1){
                        // delta_new = delta_new + delta_t/(pt_poly2(sequence[i] - delta_new) + delta_t) * (1.0 * (state.last_target_steering_angle) - delta_new);
                        float lin = std::max(std::min(0.105 * abs(state.velocity) * 3.6 - 2.75, 7.75), 0.4);
                        delta_new = delta_new + delta_t/(lin + delta_t) * (1.0 * (state.last_target_steering_angle) - delta_new);
                    }else{
                        // delta_new = delta_new + delta_t/(pt_poly2(sequence[i] - delta_new) + delta_t) * (1.0 * (sequence[i]) - delta_new);
                        float lin = std::max(std::min(0.105 * abs(state.velocity) * 3.6 - 2.75, 7.75), 0.4);
                        delta_new = delta_new + delta_t/(lin + delta_t) * (1.0 * (sequence[i]) - delta_new);
                    }
                }
            break;
        }
        return delta_new;
    }

    /**
    * Perform the control input calculation.
    *
    *@param trajectory_ref: Reference trajectory.
    */
    //CHANGE (2026-10-08): delta_t is now passed in from timer_callback instead of being recomputed here.
    //Why: timer_callback shortens delta_t near the end of the local path and builds the reference
    //trajectory with that value; the recomputed value here (and in grid_search_efficient) ignored the
    //shortening, so prediction and reference used different step lengths.
    ControlResults specific_cuda_call(ReferenceTrajectory trajectory_ref, float delta_t){
        double steering_error = delta_validation - state.steering_angle;
        std_msgs::msg::Float64 steering_error_msg;
        steering_error_msg.data = steering_error;
        steering_error_pub->publish(steering_error_msg);

        ControlResults res;
        car_msgs::msg::SteeringCMDStamped steering_command;
        steering_command.header.stamp = this->now();
        if(control_params.type == GRID_SEARCH_CPU){
            res = steerControlCPU.grid_search(state, trajectory_ref, control_params, vehicle_properties, general_params, cost_function);
            steering_command.steering.steering_angle.data = -1.0 * res.host_new_steering[0];
        }else{
            //ANALYSIS: visualize_samples selects a different controller, not just extra output (see grid_search in the .cu).
            //CHANGE (2026-10-08): both GPU variants get the same delta_t as the reference trajectory (see above).
            if(general_params.visualize_samples){
                res = steerControl.grid_search(state, trajectory_ref, control_params, vehicle_properties, general_params, cost_function, delta_t);
            }else{
                res = steerControl.grid_search_efficient(state, trajectory_ref, control_params, vehicle_properties, general_params, cost_function, delta_t);
            }
            steering_command.steering.steering_angle.data = -1.0 * res.host_new_steering[0];
            delta_validation = state.steering_angle + delta_t/(vehicle_properties.steering_delay_pt + delta_t) * (1.0 * (res.host_new_steering[0]) - state.steering_angle);
        }
        if(general_params.print_old_and_new_steering_angle){
            std::cout << "current_steering: " << state.steering_angle << ", new_steering: " << -steering_command.steering.steering_angle.data << std::endl;
        }
        //ANALYSIS: the command is sent NEGATED, but the measured steering_wheel_angle (vehicle_state_callback)
        //enters the model NOT negated. This is only consistent if the car reports the angle with the opposite
        //sign to the one it accepts. Worth one check on the car: steer left by hand, compare the sign of
        //"current_steering" in the console with the sign of "new_steering" in a left curve.
        state.last_target_steering_angle = -steering_command.steering.steering_angle.data;
        //ANALYSIS: hard-coded steering rate [steering-wheel deg/s]. The prediction models the steering as a
        //first-order lag with T = steering_delay_pt instead of this rate limit.
        steering_command.steering.steering_angle_velocity.data = 400;
        steering_cmd_publisher->publish(steering_command);
        return res;
    }

    /**
    * Read the parameter file (optimization algorithm specific parameters).
    */
    void specific_parameter_loading(){
        std::string type_string = control_params.get_type_str();
        std::string timer_string = general_params.get_timer_str();
        control_params.prediction_horizon = this->declare_parameter("control_parameters.type_specific." + type_string + std::string(".prediction_horizon"), 256);
        control_params.delta_t = this->declare_parameter("control_parameters.type_specific." + type_string + std::string(".delta_t"), 0.02);

        cost_function.a = this->declare_parameter(std::string("control_parameters.type_specific.") + type_string + std::string(".cost_function.a"), 1.0);
        cost_function.b = this->declare_parameter(std::string("control_parameters.type_specific.") + type_string + std::string(".cost_function.b"), 1);
        cost_function.c = this->declare_parameter(std::string("control_parameters.type_specific.") + type_string + std::string(".cost_function.c"), 1.0);
        cost_function.d = this->declare_parameter(std::string("control_parameters.type_specific.") + type_string + std::string(".cost_function.d"), 1.0);
        cost_function.term_a = this->declare_parameter(std::string("control_parameters.type_specific.") + type_string + std::string(".cost_function.term_a"), 1.0);
        cost_function.term_d = this->declare_parameter(std::string("control_parameters.type_specific.") + type_string + std::string(".cost_function.term_d"), 1.0);
        control_params.timer_duration = 
            std::chrono::duration<double>(this->declare_parameter(std::string("control_parameters.type_specific.") + type_string + "." + timer_string, 0.2));

        switch(control_params.type){
            case GRID_SEARCH:
            case GRID_SEARCH_CPU:
                std::vector<double> default_steps = {4.0, 2.0, 1.0, 0.5, 0.25, 0.1};
                control_params.grid_steps = this->declare_parameter("control_parameters.type_specific." + type_string + std::string(".steps"), default_steps);
                control_params.grid_steps_per_direction = this->declare_parameter("control_parameters.type_specific." + type_string + std::string(".steps_per_direction"), 5);
                control_params.grid_number_control_candidates = this->declare_parameter("control_parameters.type_specific." + type_string + std::string(".number_control_candidates"), 4);
                control_params.print_shifts = this->declare_parameter("control_parameters.type_specific." + type_string + std::string(".print_shifts"), false);
                //CHANGE (2026-10-08): configurable block layout, see ControlParams::grid_block_of_step.
                //Why: equal blocks cause the early turn-in / early unwinding (see ANALYSIS in grid_efficient).
                //Empty list (the default) = the old equal blocks, so the change is opt-in via the yaml file.
                block_starts = this->declare_parameter("control_parameters.type_specific." + type_string + std::string(".block_starts"), std::vector<int64_t>{});
            break;
        }
        build_block_table();
    }

    //Parameter value "block_starts", kept for build_block_table().
    std::vector<int64_t> block_starts;

    /**
    * CHANGE (2026-10-08): fill control_params.grid_block_of_step.
    * Why: one place decides which block drives which prediction step; the GPU kernels, the command
    * output and the visualisation all read this table instead of each repeating a formula.
    * Without "block_starts" the table reproduces the old formula (int)((float) i / N * n) exactly,
    * including its float rounding, so nothing changes for an unchanged yaml file.
    * An invalid list is rejected loudly instead of being guessed around.
    */
    void build_block_table(){
        const int n_steps = control_params.prediction_horizon;
        const int n_blocks = control_params.grid_number_control_candidates;
        //Why: c_x_ref/c_y_ref/c_c_block_of_step hold 1024 values; a longer horizon overflowed silently before.
        if(n_steps < 2 || n_steps > 1024){
            throw std::runtime_error("prediction_horizon must be between 2 and 1024");
        }
        control_params.grid_block_of_step.assign(n_steps, 0);
        if(block_starts.empty()){
            for(int i = 0; i < n_steps; i++){
                control_params.grid_block_of_step[i] = (int)((float) i / n_steps * (float) n_blocks);
            }
            return;
        }
        //Why these checks: the kernels index the candidate matrix with the block number, so a list of the
        //wrong length would read another thread's data; a start beyond the horizon would leave a block unused.
        bool valid = (int) block_starts.size() == n_blocks && block_starts[0] == 0;
        for(size_t j = 1; valid && j < block_starts.size(); j++){
            valid = block_starts[j] > block_starts[j - 1] && block_starts[j] < n_steps;
        }
        if(!valid){
            throw std::runtime_error("block_starts must have number_control_candidates entries, start with 0, "
                "increase strictly and stay below prediction_horizon");
        }
        for(int i = 0; i < n_steps; i++){
            int block = 0;
            while(block + 1 < n_blocks && i >= block_starts[block + 1]){
                block++;
            }
            control_params.grid_block_of_step[i] = block;
        }
    }


    /**
    * Read the parameter file (general parameters).
    */
    void load_parameters(){
        //CHANGE (2026-10-08): key was "wheel_base", the yaml file has "vehicle_properties.wheel_base".
        //Why: the yaml value was never read and the default 2.7 was always used, so editing the yaml did nothing.
        //The value in the yaml is 2.7 as well, so behaviour is unchanged until someone edits it.
        //Units of all values: see config/params.yaml.
        vehicle_properties.wheel_base = this->declare_parameter("wheel_base", 2.7);
        vehicle_properties.steering_delay_pt = this->declare_parameter("vehicle_properties.steering_delay_pt", 0.1);
        vehicle_properties.max_steering_angle = this->declare_parameter("vehicle_properties.max_steering_angle", 35.0);
        vehicle_properties.steering_angle_factor = this->declare_parameter("vehicle_properties.steering_angle_factor", 13.9);
        general_params.debug = this->declare_parameter("general_parameters.debug", false);
        general_params.visualize_samples = this->declare_parameter("general_parameters.visualize_samples", false);
        general_params.print_steering_sequence = this->declare_parameter("general_parameters.print_steering_sequence", false);
        general_params.print_local_position = this->declare_parameter("general_parameters.print_local_position", false);
        general_params.print_old_and_new_steering_angle = this->declare_parameter("general_parameters.print_old_and_new_steering_angle", false);
        sensor_config.fix_topic = this->declare_parameter("sensor_configuration.fix_topic", "local/position");
        sensor_config.heading_topic = this->declare_parameter("sensor_configuration.heading_topic", "local/heading");
        sensor_config.calculated_heading_topic = this->declare_parameter("sensor_configuration.calculated_heading_topic", "local/heading/calculated");
        sensor_config.use_calculated_heading = this->declare_parameter("sensor_configuration.use_calculated_heading", false);
        control_params.const_pt_t = this->declare_parameter("control_parameters.const_pt_t", true);
        control_params.type = this->declare_parameter("control_parameters.type", GRID_SEARCH); 
        control_params.max_lateral_acceleration = this->declare_parameter("control_parameters.max_lateral_acceleration", 15.0);

        specific_parameter_loading();

        //Print the parameters to the console
        std::cout << general_params << std::endl;
        std::cout << sensor_config << std::endl;
        std::cout << control_params << std::endl;
        std::cout << vehicle_properties << std::endl;
        std::cout << cost_function << std::endl;
    }

    /**
    * Visualization of the best trajectory.
    *@param res: Control results.
    */
    void specific_visualization(const ControlResults& res){
        int number = 0;

        switch(control_params.type){
            case GRID_SEARCH:
            case GRID_SEARCH_CPU:
                int steps_times_2 = control_params.grid_steps_per_direction * 2;
                number = pow(steps_times_2, control_params.grid_number_control_candidates);
                control_params.num_samples = number;
            break;
        }
        
        if(general_params.visualize_samples){
            for(int j = 0; j < number; j++){
                nav_msgs::msg::Path path;
                path.header.frame_id = namesp+"path_result";
                for(int i = 0; i < control_params.prediction_horizon; i++){
                    geometry_msgs::msg::PoseStamped pose;
                    pose.pose.position.x = res.host_x_matrix[i * number + j];
                    pose.pose.position.y = res.host_y_matrix[i * number + j];
                    path.poses.push_back(pose);
                    //printf("x: %f, y: %f \n", pose.pose.position.x, pose.pose.position.y);
                }                
                path_result->publish(path);
            }
        }
    }

public:
    PathControlMPC() : Node("PathControlMPC")
    {
        steerControl.start_profiler();
        load_parameters();
        specific_init();


        //Publishers
        path_pub = this->create_publisher<nav_msgs::msg::Path>("path_integral", 1);
        path_result = this->create_publisher<nav_msgs::msg::Path>("path_result", 1);
        path_ref_pub = this->create_publisher<nav_msgs::msg::Path>("path_ref", 1);
        steering_cmd_publisher = this->create_publisher<car_msgs::msg::SteeringCMDStamped>("steering_angle", 1);
        path_publisher = this->create_publisher<nav_msgs::msg::Path>("path_viz", 1);
        error_pub = this->create_publisher<std_msgs::msg::Float64>("position_error", 1);
        max_error_pub = this->create_publisher<std_msgs::msg::Float64>("max_position_error", 1);
        avg_error_pub = this->create_publisher<std_msgs::msg::Float64>("avg_position_error", 1);
        steering_error_pub = this->create_publisher<std_msgs::msg::Float64>("steering_error", 1);

        //Subcribers
        local_position_sub = this->create_subscription<geometry_msgs::msg::PointStamped>(sensor_config.fix_topic, 1, std::bind(&PathControlMPC::local_position_callback, this, _1));
        heading_sub = this->create_subscription<std_msgs::msg::Float64>(sensor_config.heading_topic, 1, std::bind(&PathControlMPC::heading_callback, this, _1));
        calculated_heading_sub = this->create_subscription<std_msgs::msg::Float64>(sensor_config.calculated_heading_topic, 1, std::bind(&PathControlMPC::calculated_heading_callback, this, _1));
        path_subscriber = this->create_subscription<nav_msgs::msg::Path>("local/path", 1, std::bind(&PathControlMPC::path_callback, this, _1));
        vehicle_state_sub = this->create_subscription<car_msgs::msg::VehicleStateStamped>("vehicle_state", 1, std::bind(&PathControlMPC::vehicle_state_callback, this, _1));
        profiler_sub = this->create_subscription<std_msgs::msg::Bool>("profiler", 1, std::bind(&PathControlMPC::profiler_callback, this, _1));
        gps_velocity_sub = this->create_subscription<std_msgs::msg::Float64>("gps/velocity", 1, std::bind(&PathControlMPC::velocity_callback, this, _1));
        reverse_sub = this->create_subscription<std_msgs::msg::Bool>("/reverse", 1, std::bind(&PathControlMPC::reverse_callback, this, _1));

        namesp = this->get_namespace();
        if(namesp != "/"){
            namesp += "/";
        }
        namesp = namesp.substr(1, namesp.size());
    }
    std::string namesp;

    ~PathControlMPC(){
    }

    /**
    * Free the GPU memory.
    */
    void free_memory(){
        steerControl.free_device_memory();
    }

    /**
    * Delete the control results.
    * 
    *@param res: Control results.
    */
    void delete_control_results(ControlResults res){
        if(general_params.visualize_samples){
            delete res.host_x_matrix;
            delete res.host_y_matrix;
        }
        delete res.host_new_steering;
    }

    /**
    * This method calculates the best trajectory based on the given steering angle sequence (for visualization purposes).
    * 
    *@param current_steering_angle: Current steering angle.
    *@param current_phi: Current orientation.
    *@param current_x: Current x-position.
    *@param current_y: Current y-position.
    *@param sequence: Steering angle sequence.
    *@param delta_t: Timestep size.
    */
    void calculate_path_from_sequence(float current_steering_angle, float current_phi, float current_x, float current_y, float* sequence, float delta_t){
        float new_phi = current_phi;
        const float l_wheels = vehicle_properties.wheel_base;
        const float velocity = state.velocity;
        float delta_max = std::min((float)atan(l_wheels * control_params.max_lateral_acceleration / (velocity * velocity)) * 180.0f / PI, (float) vehicle_properties.max_steering_angle);
        
        float delta_min = -delta_max;
        const float steering_factor = vehicle_properties.steering_angle_factor;
        float x_matrix[control_params.prediction_horizon];
        float y_matrix[control_params.prediction_horizon];
    
        float delta_new = current_steering_angle;
        if(abs(delta_new) < 0.1){
            delta_new = 0.0;
        }
        if(abs(delta_new) < 0.1){
            new_phi = current_phi;
        }else{
            new_phi = current_phi + velocity * (delta_t / (l_wheels / (tan(delta_new / steering_factor * PI / 180.0))));
        }
        float r = l_wheels / (tan(delta_new / steering_factor * PI / 180.0));
        float delta_phi = velocity * delta_t / r;
        float new_x  = 0.0f;
        if(abs(delta_new) < 0.1){
            new_x = current_x + velocity * delta_t * cos(current_phi);
        }else{
            new_x = current_x - r * sin(current_phi) + r * sin(current_phi + delta_phi);
        }
        x_matrix[0] = new_x;

        float new_y = 0.0f;
        if(abs(delta_new) < 0.1){
            new_y = current_y + velocity * delta_t * sin(current_phi);
        }else{
            new_y = current_y + r * cos(current_phi) - r * cos(current_phi + delta_phi);
        }

        y_matrix[0] = new_y;
        float old_y = new_y;
        float x_old = new_x;
        float phi_old = new_phi;
        
        if(general_params.print_steering_sequence){
            std::cout << "delta_new: " << delta_new << std::endl;
        }
        for(int i = 1; i < control_params.prediction_horizon; i++){
            float add_value = sequence[i];

            delta_new = specific_steering_delta_calculation(delta_new, delta_t, delta_max, sequence, i);
            
            if(abs(delta_new) < 0.1){
                delta_new = 0.0;
            }
            
            if(general_params.print_steering_sequence){
                std::cout << "delta_new-" << i << ": " << delta_new << std::endl;
            }

            if(abs(delta_new) < 0.1){
                new_phi = phi_old;
            }else{
                new_phi = phi_old + velocity * (delta_t / (l_wheels / (tan(delta_new / steering_factor * PI / 180.0))));
            }
            r = l_wheels / (tan(delta_new / steering_factor * PI / 180.0));
            delta_phi = velocity * delta_t / r;
    
            if(abs(delta_new) < 0.1){
                new_x = x_old + velocity * delta_t * cos(phi_old);
            }else{
                new_x = x_old - r * sin(phi_old) + r * sin(phi_old + delta_phi);
            }
            x_matrix[i] = new_x;

            if(abs(delta_new) < 0.1){
                new_y = old_y + velocity * delta_t * sin(phi_old);
            }else{
                new_y = old_y + r * cos(phi_old) - r * cos(phi_old + delta_phi);
            }
            y_matrix[i] = new_y;
            old_y = new_y;
            x_old = new_x;
            phi_old = new_phi;
        }

        //Publish the best trajectory
        nav_msgs::msg::Path path_integral;
        path_integral.header.frame_id = namesp+"path_integral";
        for(int i = 0; i < control_params.prediction_horizon; i++){
            geometry_msgs::msg::PoseStamped pose;
            pose.pose.position.x = x_matrix[i];
            pose.pose.position.y = y_matrix[i];
            path_integral.poses.push_back(pose);
        }
        path_pub->publish(path_integral);        
    }

private:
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
    */
    double get_x_distance(const float ref_x, const float ref_y, const float calc_x, const float calc_y, const float angle){
        double new_ref_x = ref_x * cos(angle) + ref_y * sin(angle);
        double new_calc_x = calc_x * cos(angle) + calc_y * sin(angle);
        return abs(new_ref_x - new_calc_x);
    }

    /**
    * Calculate the best steering angle by calling an optimization algorithm.
    *
    */
    void timer_callback()
    {
        float angle = atan2(path_handler.get_reference_trajectory().y[1] - path_handler.get_reference_trajectory().y[0], path_handler.get_reference_trajectory().x[1] - path_handler.get_reference_trajectory().x[0]) - PI / 2.0;
        geometry_msgs::msg::Point current_lot = path_handler.getLotPunkt(current_position);

        double error_step = get_x_distance(current_lot.x, current_lot.y, current_position.x, current_position.y, angle);
        error_count++;


        std_msgs::msg::Float64 position_error_msg;
        position_error_msg.data = error_step;
        error_pub->publish(position_error_msg);

        avg_error += error_step;

        std_msgs::msg::Float64 avg_position_error_msg;
        avg_position_error_msg.data = (avg_error / error_count);
        avg_error_pub->publish(avg_position_error_msg);

        if(error_step > max_error){
            max_error = error_step;
        }

        std_msgs::msg::Float64 max_position_error_msg;
        max_position_error_msg.data = max_error;
        max_error_pub->publish(max_position_error_msg);
        
        float delta_t = control_params.delta_t;
        if(abs(state.velocity) < 3.3){
            //normal prediction distance would be delta_t * steps *velocity (f.e. 0.02 * 256 * 8.0 = 5.12 * 8.0 = 40.96m)
            //delta_t = prediction_distance / (steps * velocity)
            float min_prediction_distance = 15.0;
            delta_t = min_prediction_distance / (control_params.prediction_horizon * abs(state.velocity));
        }
        //check if desired trajectory length exceeds the rest path length
        double desired_trajectory_length = abs(state.velocity) * delta_t * control_params.prediction_horizon;
        double trajectory_length = path_handler.check_length(path_handler.getNextIndex(current_position), desired_trajectory_length, path_handler.getLotPunkt(current_position));
        if(trajectory_length < desired_trajectory_length){
            //ANALYSIS: this shortened delta_t used to reach only the reference trajectory.
            //CHANGE (2026-10-08): it is now passed on to the prediction too (specific_cuda_call).
            delta_t = trajectory_length / (abs(state.velocity) * control_params.prediction_horizon);
        }
        ReferenceTrajectory trajectory_ref = path_handler.create_reference_trajectory(delta_t, current_position, abs(state.velocity), control_params.prediction_horizon);
        path_ref_pub->publish(update_reference_trajecotry(trajectory_ref));

        if(trajectory_length > 0.01){
            //CHANGE (2026-10-08): pass the delta_t the reference trajectory was built with.
            ControlResults res = specific_cuda_call(trajectory_ref, delta_t);

            calculate_path_from_sequence(state.steering_angle, state.heading, state.x, state.y, res.host_new_steering, delta_t);
            if(general_params.print_local_position){
                std::cout << "x: " << state.x << ", y: " << state.y << std::endl;
            }

            specific_visualization(res);
            delete_control_results(res);
        }else{
            car_msgs::msg::SteeringCMDStamped steering_command;
            steering_command.header.stamp = this->now();
            steering_command.steering.steering_angle.data = 0.0;
            steering_command.steering.steering_angle_velocity.data = 400;
            steering_cmd_publisher->publish(steering_command);

            state.last_target_steering_angle = 0.0;
        }
    }

    //Publish the reference trajectory
    nav_msgs::msg::Path update_reference_trajecotry(ReferenceTrajectory trajectory_ref){
        nav_msgs::msg::Path path_ref;
        path_ref.header.frame_id = namesp+"path_ref";
        for(int i = 0; i < control_params.prediction_horizon; i++){
            geometry_msgs::msg::PoseStamped pose;
            pose.pose.position.x = trajectory_ref.x[i];
            pose.pose.position.y = trajectory_ref.y[i];
            path_ref.poses.push_back(pose);
        }
        return path_ref;
    }

    //Subscriber callbacks
    //Get the local vehicle position.
    void local_position_callback(const geometry_msgs::msg::PointStamped::SharedPtr msg) {
        local_position_received = true;

        state.x = msg->point.x;
        state.y = msg->point.y;

        current_position.x = state.x;
        current_position.y = state.y;
    }

    //Get the current velocity.
    void velocity_callback(const std_msgs::msg::Float64::SharedPtr msg) {
        gps_velocity = true;
        //ANALYSIS: expects km/h (divided by 3.6 below, minimum 3.6 km/h). If "gps/velocity" publishes m/s,
        //the model runs 3.6x too slow and the horizon is 3.6x too short.
        double current_velocity = msg->data;

        if(current_velocity < 3.6){
            current_velocity = 3.6;
        }
        float velocity_factor = 1.0;
        if(state.reverse_driving){
            velocity_factor = -velocity_factor;
        }
        state.velocity = current_velocity / 3.6 * velocity_factor;
    }

    //Get the vehicle heading (calculated by using the last two local vehicle positions).
    void calculated_heading_callback(const std_msgs::msg::Float64::SharedPtr msg) {
        if(sensor_config.use_calculated_heading){
            float head = msg->data;
            if(state.reverse_driving){
                head = head - 180.0;
                if(head < 0.0){
                    head += 360.0;
                }
            }
            state.heading = MathUtils::deg2rad(head);
        }
    }

    //Get the vehicle heading (calculated by a sensor)
    void heading_callback(const std_msgs::msg::Float64::SharedPtr msg) {
        if(!sensor_config.use_calculated_heading){
            state.heading = MathUtils::deg2rad(msg->data);
        }
    }

    //Get the current steering angle and velocity
    void vehicle_state_callback(const car_msgs::msg::VehicleStateStamped::SharedPtr msg){
        if(!gps_velocity){
            double current_velocity = (msg->vehicle_state.wheels.lr_speed.data +
                msg->vehicle_state.wheels.rr_speed.data) / 2.0;

            //state.steering_angle = msg->vehicle_state.steering_wheel.steering_wheel_angle.data;
            if(current_velocity < 3.6){
                current_velocity = 3.6;
            }
            float velocity_factor = 1.0;
            if(state.reverse_driving){
                velocity_factor = -velocity_factor;
            }
            state.velocity = current_velocity / 3.6 * velocity_factor;
        }
        state.steering_angle = msg->vehicle_state.steering_wheel.steering_wheel_angle.data;
    }

    
    //The path callback is used to switch the local path whenever a new path is available
    void path_callback(const nav_msgs::msg::Path::SharedPtr msg) {
        nav_msgs::msg::Path path = *msg;
        if(local_position_received) {
                //use new path
                if(path.poses.size() > 0){
                    path_handler.set_path(path);
                    //start the timer for the steering-angle-calculation
                    if(first_path_callback){
                        timer_ = this->create_wall_timer(control_params.timer_duration, std::bind(&PathControlMPC::timer_callback, this));
                        first_path_callback = false;
                    }
                }
        }
    }

    //This callback is only used to stop the application when it is executed by the NVIDIA Profiler. 
    void profiler_callback(const std_msgs::msg::Bool::SharedPtr msg){
        if(msg->data){
            steerControl.stop_profiler();
            exit(0);
        }
    }

    void reverse_callback(const std_msgs::msg::Bool::SharedPtr msg){
        state.reverse_driving = msg->data;
    }

    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char * argv[])
{
    rclcpp::init(argc, argv);
    std::shared_ptr<PathControlMPC> mpcNode = std::make_shared<PathControlMPC>();
    rclcpp::spin(mpcNode);
    mpcNode->free_memory();
    rclcpp::shutdown();

    return 0;
}
