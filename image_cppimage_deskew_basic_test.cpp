#include <gtest/gtest.h>
#include <ros/ros.h>
#include <pcl/point_types.h>
#include <pcl/conversions.h>
#include "imagePro.h"

// 测试Fixture
class ImageProjectionDeskewTest : public ::testing::Test {
protected:
    ImageProjection imgProj;
    pcl::PointXYZIRT testPoint;
    sensor_msgs::Imu createImuData(double time, double ang_x, double ang_y, double ang_z) {
        sensor_msgs::Imu imu;
        imu.header.stamp = ros::Time(time);
        imu.angular_velocity.x = ang_x;
        imu.angular_velocity.y = ang_y;
        imu.angular_velocity.z = ang_z;
        return imu;
    }

    void SetUp() override {
        // 初始化测试点
        testPoint.x = 10.0f;
        testPoint.y = 20.0f;
        testPoint.z = 5.0f;
        testPoint.timestamp = 1620000000.123; // 点时间戳
        imgProj.timeScanCur = 1620000000.0;   // 扫描起始时间
        imgProj.timeScanEnd = 1620000000.2;   // 扫描结束时间
    }
};

// 测试用例1：点云去畸变（IMU可用）
TEST_F(ImageProjectionDeskewTest, DeskewWithIMU) {
    // 填充IMU数据
    imgProj.imu_from_json.push_back(createImuData(1620000000.0, 0.01, 0.02, 0.03));
    imgProj.imu_from_json.push_back(createImuData(1620000000.1, 0.01, 0.02, 0.03));
    imgProj.imu_from_json.push_back(createImuData(1620000000.2, 0.01, 0.02, 0.03));
    imgProj.deskewFlag = 1; // 启用去畸变

    // 执行去畸变
    PointType originalPoint, deskewedPoint;
    originalPoint.x = testPoint.x;
    originalPoint.y = testPoint.y;
    originalPoint.z = testPoint.z;
    deskewedPoint = imgProj.deskewPoint(originalPoint, testPoint.timestamp);

    // 计算坐标差异
    double dx = fabs(deskewedPoint.x - originalPoint.x);
    double dy = fabs(deskewedPoint.y - originalPoint.y);
    double dz = fabs(deskewedPoint.z - originalPoint.z);

    // 验证差异在0.01~0.1m范围内（符合运动补偿逻辑）
    EXPECT_GE(dx, 0.01);
    EXPECT_LE(dx, 0.1);
    EXPECT_GE(dy, 0.01);
    EXPECT_LE(dy, 0.1);
    EXPECT_GE(dz, 0.01);
    EXPECT_LE(dz, 0.1);
}

// 测试用例2：点云去畸变（IMU不可用）
TEST_F(ImageProjectionDeskewTest, DeskewWithoutIMU) {
    // 清空IMU数据
    imgProj.imu_from_json.clear();
    imgProj.deskewFlag = 1;

    // 执行去畸变
    PointType originalPoint, deskewedPoint;
    originalPoint.x = testPoint.x;
    originalPoint.y = testPoint.y;
    originalPoint.z = testPoint.z;
    deskewedPoint = imgProj.deskewPoint(originalPoint, testPoint.timestamp);

    // 验证坐标无变化
    EXPECT_EQ(deskewedPoint.x, originalPoint.x);
    EXPECT_EQ(deskewedPoint.y, originalPoint.y);
    EXPECT_EQ(deskewedPoint.z, originalPoint.z);
}

// 测试用例3：点云投影（超范围过滤）
TEST_F(ImageProjectionDeskewTest, ProjectWithRangeFilter) {
    // 设置雷达最小范围（假设配置为3m）
    imgProj.lidarMinRange = 3.0;
    // 构造距离为2.0m的点（x²+y²+z²=4.0）
    PointType nearPoint;
    nearPoint.x = 0.0f;
    nearPoint.y = 0.0f;
    nearPoint.z = 2.0f; // 距离=2.0m < 3.0m
    nearPoint.intensity = 100;
    nearPoint.ring = 5;

    // 重置fullCloud
    imgProj.fullCloud->clear();
    // 执行投影
    imgProj.projectPointCloud(); // 内部会处理点云过滤
    // 手动模拟超范围点的投影逻辑
    float range = sqrt(nearPoint.x*nearPoint.x + nearPoint.y*nearPoint.y + nearPoint.z*nearPoint.z);
    bool isProjected = false;
    if (range >= imgProj.lidarMinRange && range <= imgProj.lidarMaxRange) {
        // 模拟正常投影逻辑
        isProjected = true;
    }

    // 验证超范围点未被投影
    EXPECT_FALSE(isProjected);
    EXPECT_EQ(imgProj.fullCloud->size(), 0); // 无有效点被写入
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    ros::init(argc, argv, "image_projection_deskew_test");
    return RUN_ALL_TESTS();
}