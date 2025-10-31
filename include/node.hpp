#ifndef NODE_HPP_
#define NODE_HPP_

#include <chrono>
#include <iostream>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include "tf2_ros/buffer.h"
#include <tf2/exceptions.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>

#include "base_interfaces/msg/ballpointincamera.hpp"
#include "base_interfaces/msg/tocamera.hpp"
#include "base_interfaces/msg/hitball.hpp"

class BinocularCameraNode : public rclcpp::Node
{
public:
    BinocularCameraNode() : Node("binocular_camera")
    {
        //初始化发布者
        publisher_ = this->create_publisher<geometry_msgs::msg::PointStamped>("ball_point_in_world", 10);
        flag_publisher_ = this->create_publisher<base_interfaces::msg::Hitball>("/hit_ball_l515", 10);
        tf_buffer_ = std::make_shared<tf2_ros::Buffer>(this->get_clock());
        tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);
    }

    void publish_ball_info(float x, float y, float z)
    {
        z += 120;
        x /= 1000;
        y /= 1000;
        z /= 1000;
        geometry_msgs::msg::PointStamped ball_point_in_camera;
        ball_point_in_camera.header.frame_id = "camera"; 
        ball_point_in_camera.point.x = x;
        ball_point_in_camera.point.y = y;
        ball_point_in_camera.point.z = z;
        cout << "store data done" << endl;
        geometry_msgs::msg::PointStamped ball_point_in_world = tf_buffer_->transform(ball_point_in_camera, "world");

        publisher_ -> publish(ball_point_in_world);
    }

    void publish_flag_info(const base_interfaces::msg::Hitball& msg)
    {
        flag_publisher_->publish(msg);
    }

private:
    rclcpp::Publisher<geometry_msgs::msg::PointStamped>::SharedPtr publisher_;
    rclcpp::Publisher<base_interfaces::msg::Hitball>::SharedPtr flag_publisher_;
    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
};

#endif