#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <pcl/conversions.h>
#include <pcl/point_types.h>
#include <pcl/PCLPointCloud2.h>
#include "imagePro.h"
#include "ros/console.h"

// 辅助类：捕获ROS日志输出
class ROSLogCapture {
public:
    ROSLogCapture() {
        // 保存原有日志回调
        original_callback_ = ros::console::get_logger_callback();
        // 设置自定义日志回调
        ros::console::set_logger_callback([this](const ros::console::LogRecord& record) {
            logs_.push_back(record.getMessage());
            // 调用原有回调确保正常输出
            if (original_callback_) original_callback_(record);
        });
    }

    ~ROSLogCapture() {
        // 恢复原有日志回调
        ros::console::set_logger_callback(original_callback_);
    }

    bool hasError(const std::string& message) {
        for (const auto& log : logs_) {
            if (log.find(message) != std::string::npos) {
                return true;
            }
        }
        return false;
    }

private:
    std::vector<std::string> logs_;
    ros::console::LoggerCallback original_callback_;
};

// 测试 fixture
class ImageProjectionTest : public ::testing::Test {
protected:
    std::unique_ptr<ImageProjection> imageProj;
    rclcpp::Node::SharedPtr node;

    void SetUp() override {
        rclcpp::init(0, nullptr);
        imageProj = std::make_unique<ImageProjection>();
    }

    void TearDown() override {
        rclcpp::shutdown();
    }

    // 生成含NaN点的非dense点云消息
    sensor_msgs::msg::PointCloud2 createCloudWithNaN() {
        pcl::PointCloud<pcl::PointXYZI> cloud;
        // 添加有效点
        cloud.push_back(pcl::PointXYZI(1.0f, 2.0f, 3.0f, 100));
        // 添加NaN点
        cloud.push_back(pcl::PointXYZI(std::nanf(""), std::nanf(""), std::nanf(""), 0));
        // 非dense标志
        cloud.is_dense = false;

        sensor_msgs::msg::PointCloud2 ros_cloud;
        pcl::toROSMsg(cloud, ros_cloud);
        ros_cloud.header.frame_id = "base_link";
        return ros_cloud;
    }

    // 生成不含ring字段的点云消息
    sensor_msgs::msg::PointCloud2 createCloudWithoutRing() {
        pcl::PointCloud<pcl::PointXYZI> cloud;
        cloud.push_back(pcl::PointXYZI(1.0f, 2.0f, 3.0f, 100));
        cloud.push_back(pcl::PointXYZI(4.0f, 5.0f, 6.0f, 200));
        cloud.is_dense = true;

        sensor_msgs::msg::PointCloud2 ros_cloud;
        pcl::toROSMsg(cloud, ros_cloud);
        // 移除ring字段（PointXYZI格式天然不含ring）
        ros_cloud.header.frame_id = "base_link";
        return ros_cloud;
    }
};

// 测试用例1：含NaN点的非dense点云
TEST_F(ImageProjectionTest, CachePointCloudWithNaN) {
    ROSLogCapture log_capture;
    auto cloud_msg = createCloudWithNaN();

    // 执行测试
    bool result = imageProj->cachePointCloud(cloud_msg);

    // 验证结果
    EXPECT_FALSE(result);
    EXPECT_TRUE(log_capture.hasError("Point cloud is not in dense format, please remove NaN points first!"));
}

// 测试用例2：不含ring字段的点云
TEST_F(ImageProjectionTest, CachePointCloudWithoutRing) {
    ROSLogCapture log_capture;
    auto cloud_msg = createCloudWithoutRing();

    // 首次调用会检测ring字段
    bool result = imageProj->cachePointCloud(cloud_msg);

    // 验证结果
    EXPECT_FALSE(result);
    // 注意：原代码中未直接输出ROS_ERROR，但会触发ros::shutdown()
    // 这里通过检查节点状态间接验证
    EXPECT_FALSE(rclcpp::ok());
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}