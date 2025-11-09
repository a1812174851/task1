i#include <gtest/gtest.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <nav_msgs/Path.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <thread>
#include <chrono>

// 测试类：用于订阅话题并存储接收的消息
class LioSamPublisherTest : public testing::Test {
protected:
    ros::NodeHandle nh;
    ros::Subscriber sub_deskewed;
    ros::Subscriber sub_corner;
    ros::Subscriber sub_surface;
    ros::Subscriber sub_trajectory;
    ros::Subscriber sub_path;

    // 存储接收的消息
    sensor_msgs::PointCloud2::ConstPtr deskewed_cloud;
    sensor_msgs::PointCloud2::ConstPtr corner_cloud;
    sensor_msgs::PointCloud2::ConstPtr surface_cloud;
    sensor_msgs::PointCloud2::ConstPtr trajectory_cloud;
    nav_msgs::Path::ConstPtr path_msg;

    // 预期的参考数据
    pcl::PointCloud<pcl::PointXYZ> extracted_cloud;  // 模拟extractedCloud
    pcl::PointCloud<pcl::PointXYZ> key_poses_3d;     // 模拟cloudKeyPoses3D

    void SetUp() override {
        // 初始化参考点云（模拟数据）
        for (int i = 0; i < 100; ++i) {
            extracted_cloud.points.emplace_back(i, i+1, i+2);
        }
        for (int i = 0; i < 10; ++i) {
            key_poses_3d.points.emplace_back(i*10, i*10+1, i*10+2);
        }

        // 订阅话题
        sub_deskewed = nh.subscribe<sensor_msgs::PointCloud2>(
            "lio_sam_offline/deskew/cloud_deskewed", 10,
            &LioSamPublisherTest::deskewedCallback, this);
        
        sub_corner = nh.subscribe<sensor_msgs::PointCloud2>(
            "cloud_corner", 10,
            &LioSamPublisherTest::cornerCallback, this);
        
        sub_surface = nh.subscribe<sensor_msgs::PointCloud2>(
            "cloud_surface", 10,
            &LioSamPublisherTest::surfaceCallback, this);
        
        sub_trajectory = nh.subscribe<sensor_msgs::PointCloud2>(
            "lio_sam_offline/mapping/trajectory", 10,
            &LioSamPublisherTest::trajectoryCallback, this);
        
        sub_path = nh.subscribe<nav_msgs::Path>(
            "lio_sam_offline/mapping/path", 10,
            &LioSamPublisherTest::pathCallback, this);

        // 等待节点初始化
        ros::Duration(1.0).sleep();
    }

    // 回调函数：存储接收的消息
    void deskewedCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
        deskewed_cloud = msg;
    }
    void cornerCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
        corner_cloud = msg;
    }
    void surfaceCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
        surface_cloud = msg;
    }
    void trajectoryCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
        trajectory_cloud = msg;
    }
    void pathCallback(const nav_msgs::Path::ConstPtr& msg) {
        path_msg = msg;
    }

    // 等待消息接收（超时时间5秒）
    bool waitForMessage(const ros::Subscriber& sub, int timeout_ms = 5000) {
        auto start = std::chrono::steady_clock::now();
        while (ros::ok()) {
            ros::spinOnce();
            if (sub.getNumPublishers() > 0) {
                return true;
            }
            if (std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start).count() > timeout_ms) {
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        return false;
    }
};

// 测试1：去畸变点云发布
TEST_F(LioSamPublisherTest, DeskewedCloudPublish) {
    // 调用publishClouds（假设该函数可直接调用或通过ROS服务触发）
    // 此处模拟调用：实际测试中需替换为真实调用方式
    ROS_INFO("Calling publishClouds...");
    
    // 等待消息接收
    ASSERT_TRUE(waitForMessage(sub_deskewed)) << "超时未收到去畸变点云话题";
    ASSERT_TRUE(deskewed_cloud != nullptr);

    // 转换为PCL点云进行比较
    pcl::PointCloud<pcl::PointXYZ> received_cloud;
    pcl::fromROSMsg(*deskewed_cloud, received_cloud);

    // 验证点云数量一致
    EXPECT_EQ(received_cloud.size(), extracted_cloud.size()) 
        << "去畸变点云数量与extractedCloud不一致";

    // 验证时间戳匹配（假设extractedCloud的时间戳已知，此处用当前时间模拟）
    ros::Time expected_stamp = ros::Time::now();  // 实际应替换为extractedCloud的时间戳
    EXPECT_NEAR(deskewed_cloud->header.stamp.toSec(), expected_stamp.toSec(), 0.001)
        << "去畸变点云时间戳不匹配";
}

// 测试2：特征点云发布
TEST_F(LioSamPublisherTest, FeatureCloudPublish) {
    // 调用publishFeatureCloud
    ROS_INFO("Calling publishFeatureCloud...");
    
    // 等待角点和面点云
    ASSERT_TRUE(waitForMessage(sub_corner)) << "超时未收到cloud_corner话题";
    ASSERT_TRUE(waitForMessage(sub_surface)) << "超时未收到cloud_surface话题";
    ASSERT_TRUE(corner_cloud != nullptr);
    ASSERT_TRUE(surface_cloud != nullptr);

    // 验证点云非空
    EXPECT_GT(corner_cloud->width * corner_cloud->height, 0) << "角点云为空";
    EXPECT_GT(surface_cloud->width * surface_cloud->height, 0) << "面点云为空";

    // 验证帧ID
    EXPECT_EQ(corner_cloud->header.frame_id, "base_link") << "角点云帧ID错误";
    EXPECT_EQ(surface_cloud->header.frame_id, "base_link") << "面点云帧ID错误";
}

// 测试3：轨迹发布
TEST_F(LioSamPublisherTest, TrajectoryPublish) {
    // 添加10个关键帧（模拟）
    ROS_INFO("Adding 10 key frames...");
    
    // 调用轨迹发布逻辑（实际测试中需替换为真实调用）
    ROS_INFO("Publishing trajectory...");
    
    // 等待轨迹消息
    ASSERT_TRUE(waitForMessage(sub_trajectory)) << "超时未收到trajectory话题";
    ASSERT_TRUE(trajectory_cloud != nullptr);

    // 验证点云数量
    pcl::PointCloud<pcl::PointXYZ> received_trajectory;
    pcl::fromROSMsg(*trajectory_cloud, received_trajectory);
    EXPECT_EQ(received_trajectory.size(), 10) << "轨迹点云数量不为10";

    // 验证坐标与cloudKeyPoses3D一致
    for (size_t i = 0; i < 10; ++i) {
        EXPECT_NEAR(received_trajectory.points[i].x, key_poses_3d.points[i].x, 0.001);
        EXPECT_NEAR(received_trajectory.points[i].y, key_poses_3d.points[i].y, 0.001);
        EXPECT_NEAR(received_trajectory.points[i].z, key_poses_3d.points[i].z, 0.001);
    }
}

// 测试4：路径发布
TEST_F(LioSamPublisherTest, PathPublish) {
    // 添加5个关键帧（模拟）
    ROS_INFO("Adding 5 key frames...");
    
    // 调用路径发布逻辑（实际测试中需替换为真实调用）
    ROS_INFO("Publishing path...");
    
    // 等待路径消息
    ASSERT_TRUE(waitForMessage(sub_path)) << "超时未收到path话题";
    ASSERT_TRUE(path_msg != nullptr);

    // 验证Pose数量
    EXPECT_EQ(path_msg->poses.size(), 5) << "路径包含的Pose数量不为5";

    // 验证帧ID
    for (const auto& pose : path_msg->poses) {
        EXPECT_EQ(pose.header.frame_id, "odom") << "路径Pose帧ID错误";
    }
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    ros::init(argc, argv, "test_lio_sam_publisher");
    std::thread t([]{ ros::spin(); });  // 启动ROS回调线程
    int result = RUN_ALL_TESTS();
    t.join();
    return result;
}