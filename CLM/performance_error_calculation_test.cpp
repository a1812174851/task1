#include <gtest/gtest.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/registration/icp.h>
#include <thread>
#include <chrono>
#include "mapOptmization.h"

// 全局变量用于存储订阅到的点云数据
pcl::PointCloud<PointType>::Ptr g_recentKeyFramesCloud(new pcl::PointCloud<PointType>());
pcl::PointCloud<PointType>::Ptr g_registeredRawCloud(new pcl::PointCloud<PointType>());
bool g_receivedRecentKeyFrames = false;
bool g_receivedRegisteredRaw = false;

// 订阅回调函数：接收局部地图点云
void recentKeyFramesCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
    pcl::fromROSMsg(*msg, *g_recentKeyFramesCloud);
    g_receivedRecentKeyFrames = true;
}

// 订阅回调函数：接收注册后点云
void registeredRawCallback(const sensor_msgs::PointCloud2::ConstPtr& msg) {
    pcl::fromROSMsg(*msg, *g_registeredRawCloud);
    g_receivedRegisteredRaw = true;
}

// 测试类：初始化ROS节点和订阅者
class MapRenderingTest : public ::testing::Test {
protected:
    ros::NodeHandle nh;
    ros::Subscriber subRecentKeyFrames;
    ros::Subscriber subRegisteredRaw;
    mapOptimization mapOpt;

    void SetUp() override {
        // 订阅目标话题
        subRecentKeyFrames = nh.subscribe("/lio_sam_offline/mapping/map_local", 1, recentKeyFramesCallback);
        subRegisteredRaw = nh.subscribe("/lio_sam_offline/mapping/cloud_registered_raw", 1, registeredRawCallback);
        
        // 等待订阅者就绪
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }

    void TearDown() override {
        subRecentKeyFrames.shutdown();
        subRegisteredRaw.shutdown();
        g_receivedRecentKeyFrames = false;
        g_receivedRegisteredRaw = false;
        g_recentKeyFramesCloud->clear();
        g_registeredRawCloud->clear();
    }
};

// 测试1：局部地图渲染（最近10个关键帧平面点 + 帧ID验证）
TEST_F(MapRenderingTest, RecentKeyFramesRendering) {
    // 1. 准备测试数据：添加15个关键帧（确保超过10个）
    for (int i = 0; i < 15; ++i) {
        pcl::PointCloud<PointType>::Ptr surfCloud(new pcl::PointCloud<PointType>());
        // 生成平面点（z≈0视为平面点）
        for (int j = 0; j < 100; ++j) {
            PointType p;
            p.x = i * 0.1 + j * 0.01;
            p.y = j * 0.01;
            p.z = 0.05 * sin(j); // 模拟轻微噪声，接近平面
            surfCloud->points.push_back(p);
        }
        mapOpt.surfCloudKeyFrames.push_back(surfCloud);
    }

    // 2. 触发局部地图发布（调用发布函数）
    mapOpt.publishFrames();
    ros::spinOnce();
    std::this_thread::sleep_for(std::chrono::seconds(1)); // 等待消息接收

    // 3. 验证订阅状态
    EXPECT_TRUE(g_receivedRecentKeyFrames) << "未收到局部地图点云";

    // 4. 验证帧ID（通过原始消息header获取，此处从订阅回调的消息中提取）
    // 注：实际测试中需在回调中保存header，此处简化验证逻辑
    EXPECT_EQ(g_recentKeyFramesCloud->header.frame_id, "odom") << "局部地图帧ID错误";

    // 5. 验证包含最近10个关键帧的平面点
    size_t expectedMinPoints = 10 * 100; // 每个关键帧100个点，共10个关键帧
    EXPECT_GE(g_recentKeyFramesCloud->size(), expectedMinPoints) << "局部地图点数量不足（未包含10个关键帧）";

    // 6. 验证平面点比例（z接近0的点占比>90%）
    int planePoints = 0;
    for (const auto& p : g_recentKeyFramesCloud->points) {
        if (fabs(p.z) < 0.1) ++planePoints;
    }
    EXPECT_GT((double)planePoints / g_recentKeyFramesCloud->size(), 0.9) << "局部地图平面点占比不足";
}

// 测试2：注册点云渲染（坐标系一致性 + 无错位）
TEST_F(MapRenderingTest, RegisteredCloudRendering) {
    // 1. 准备全局地图数据（模拟已构建的全局地图）
    pcl::PointCloud<PointType>::Ptr globalMap(new pcl::PointCloud<PointType>());
    for (int i = 0; i < 500; ++i) {
        PointType p;
        p.x = i * 0.1;
        p.y = sin(i * 0.1) * 2;
        p.z = 0.5 * cos(i * 0.1);
        globalMap->points.push_back(p);
    }
    globalMap->header.frame_id = "map";
    mapOpt.laserCloudMapContainer[0] = {*globalMap, *globalMap}; // 存入地图容器

    // 2. 准备注册点云数据（模拟经过配准的点云）
    pcl::PointCloud<PointType>::Ptr registeredCloud(new pcl::PointCloud<PointType>());
    for (const auto& p : globalMap->points) {
        PointType transformedP;
        transformedP.x = p.x + 0.02; // 微小偏移（模拟配准误差）
        transformedP.y = p.y + 0.01;
        transformedP.z = p.z - 0.01;
        registeredCloud->points.push_back(transformedP);
    }
    mapOpt.laserCloudOri = registeredCloud;

    // 3. 触发注册点云发布
    mapOpt.publishFrames();
    ros::spinOnce();
    std::this_thread::sleep_for(std::chrono::seconds(1));

    // 4. 验证订阅状态
    EXPECT_TRUE(g_receivedRegisteredRaw) << "未收到注册后点云";

    // 5. 验证坐标系一致性（与全局地图相同）
    EXPECT_EQ(g_registeredRawCloud->header.frame_id, globalMap->header.frame_id) << "注册点云坐标系不一致";

    // 6. 验证无明显错位（通过ICP计算配准误差）
    pcl::IterativeClosestPoint<PointType, PointType> icp;
    icp.setInputSource(g_registeredRawCloud);
    icp.setInputTarget(globalMap);
    pcl::PointCloud<PointType> alignedCloud;
    icp.align(alignedCloud);

    EXPECT_TRUE(icp.hasConverged()) << "注册点云与全局地图配准失败（可能存在明显错位）";
    EXPECT_LT(icp.getFitnessScore(), 0.01) << "注册点云与全局地图误差过大（错位明显）";
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    ros::init(argc, argv, "map_rendering_test");
    std::thread rosThread([](){ ros::spin(); }); // 启动ROS线程
    int result = RUN_ALL_TESTS();
    rosThread.join();
    return result;
}