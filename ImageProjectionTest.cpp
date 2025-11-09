#include <gtest/gtest.h>
#include <ros/ros.h>
#include <ros/console.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include "imagePro.h"
#include "mapOptmization.h"

// 定义点云类型（需与项目中一致）
typedef pcl::PointXYZI PointType;
typedef pcl::PointXYZIRT PointXYZIRT;

// 辅助函数：捕获ROS警告日志
class ROSWarnListener {
public:
    bool hasWarn = false;
    ROSWarnListener() {
        ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME, ros::console::levels::WARN);
        sub = nh.subscribe("/rosout", 10, &ROSWarnListener::rosoutCallback, this);
    }
    void rosoutCallback(const rosgraph_msgs::Log::ConstPtr& msg) {
        if (msg->level == rosgraph_msgs::Log::WARN && msg->msg.find("Not enough features!") != std::string::npos) {
            hasWarn = true;
        }
    }
private:
    ros::NodeHandle nh;
    ros::Subscriber sub;
};

// 1. 边缘特征提取测试（正常阈值）
TEST(FeatureExtractionTest, EdgeFeatureNormalThreshold) {
    ImageProjection imgPro;
    imgPro.edgeThreshold = 0.1;
    const int edgeFeatureMinValidNum = 10;

    // 构造矩形轮廓点云（模拟物体边缘）
    pcl::PointCloud<PointXYZIRT>::Ptr testCloud(new pcl::PointCloud<PointXYZIRT>());
    for (float x = 0; x < 5; x += 0.1) {
        PointXYZIRT pt;
        pt.x = x; pt.y = 0; pt.z = 1; pt.ring = 5; pt.timestamp = 0;
        testCloud->points.push_back(pt);
        pt.y = 5;  // 右侧边缘
        testCloud->points.push_back(pt);
    }
    for (float y = 0; y < 5; y += 0.1) {
        PointXYZIRT pt;
        pt.x = 0; pt.y = y; pt.z = 1; pt.ring = 5; pt.timestamp = 0;
        testCloud->points.push_back(pt);
        pt.x = 5;  // 下边缘
        testCloud->points.push_back(pt);
    }

    // 处理点云并验证
    sensor_msgs::PointCloud2 rosCloud;
    pcl::toROSMsg(*testCloud, rosCloud);
    imgPro.cloudHandler(rosCloud);
    imgPro.featureExtraction();  // 显式调用特征提取

    EXPECT_GE(imgPro.cornerCloud->size(), edgeFeatureMinValidNum);
    // 验证边缘点集中在轮廓（z≈1，x/y在0或5附近）
    int contourPoints = 0;
    for (const auto& pt : imgPro.cornerCloud->points) {
        if (fabs(pt.z - 1) < 0.1 && (fabs(pt.x) < 0.1 || fabs(pt.x - 5) < 0.1 || 
                                     fabs(pt.y) < 0.1 || fabs(pt.y - 5) < 0.1)) {
            contourPoints++;
        }
    }
    EXPECT_GE(contourPoints, imgPro.cornerCloud->size() * 0.8);
}

// 2. 平面特征提取测试（正常阈值）
TEST(FeatureExtractionTest, SurfFeatureNormalThreshold) {
    ImageProjection imgPro;
    imgPro.surfThreshold = 0.01;
    const int surfFeatureMinValidNum = 100;

    // 构造地面点云（z=0平面）
    pcl::PointCloud<PointXYZIRT>::Ptr testCloud(new pcl::PointCloud<PointXYZIRT>());
    for (float x = -10; x < 10; x += 0.5) {
        for (float y = -10; y < 10; y += 0.5) {
            PointXYZIRT pt;
            pt.x = x; pt.y = y; pt.z = 0; pt.ring = 0; pt.timestamp = 0;
            testCloud->points.push_back(pt);
        }
    }

    // 处理点云并验证
    sensor_msgs::PointCloud2 rosCloud;
    pcl::toROSMsg(*testCloud, rosCloud);
    imgPro.cloudHandler(rosCloud);
    imgPro.featureExtraction();

    EXPECT_GE(imgPro.surfaceCloud->size(), surfFeatureMinValidNum);
    // 验证平面点集中在地面（z≈0）
    int groundPoints = 0;
    for (const auto& pt : imgPro.surfaceCloud->points) {
        if (fabs(pt.z) < 0.1) groundPoints++;
    }
    EXPECT_GE(groundPoints, imgPro.surfaceCloud->size() * 0.9);
}

// 3. 特征提取（数量不足）测试
TEST(OptimizationTest, InsufficientFeatures) {
    mapOptimization mapOpt;
    ROSWarnListener warnListener;

    // 构造仅5个有效特征点的点云
    pcl::PointCloud<PointType>::Ptr cornerCloud(new pcl::PointCloud<PointType>());
    pcl::PointCloud<PointType>::Ptr surfCloud(new pcl::PointCloud<PointType>());
    for (int i = 0; i < 5; i++) {
        PointType pt;
        pt.x = i; pt.y = i; pt.z = 0;
        cornerCloud->points.push_back(pt);
    }

    // 封装为cloud_info消息
    lio_sam_offline::cloud_info msg;
    pcl::toROSMsg(*cornerCloud, msg.cloud_corner);
    pcl::toROSMsg(*surfCloud, msg.cloud_surface);
    msg.header.stamp = ros::Time::now();

    // 执行优化并验证
    mapOpt.mapOptiProcess(msg);
    EXPECT_TRUE(warnListener.hasWarn);  // 验证警告输出
    // 验证未执行优化（通过检查位姿是否与初始值一致）
    float initialPose[6] = {0};
    for (int i = 0; i < 6; i++) {
        EXPECT_NEAR(mapOpt.transformTobeMapped[i], initialPose[i], 1e-6);
    }
}

// 4. scan-to-map 优化（正常迭代）测试
TEST(OptimizationTest, NormalIteration) {
    mapOptimization mapOpt;

    // 构造足够的特征点（边缘+平面）
    pcl::PointCloud<PointType>::Ptr cornerCloud(new pcl::PointCloud<PointType>());
    pcl::PointCloud<PointType>::Ptr surfCloud(new pcl::PointCloud<PointType>());
    for (int i = 0; i < 200; i++) {  // 边缘点200个
        PointType pt;
        pt.x = i * 0.1; pt.y = 0; pt.z = 1;
        cornerCloud->points.push_back(pt);
    }
    for (int i = 0; i < 500; i++) {  // 平面点500个
        PointType pt;
        pt.x = (i % 20) * 0.5; pt.y = (i / 20) * 0.5; pt.z = 0;
        surfCloud->points.push_back(pt);
    }

    // 封装消息并执行优化
    lio_sam_offline::cloud_info msg;
    pcl::toROSMsg(*cornerCloud, msg.cloud_corner);
    pcl::toROSMsg(*surfCloud, msg.cloud_surface);
    msg.header.stamp = ros::Time::now();
    msg.odomAvailable = true;
    msg.initialGuessX = 0.1;  // 初始位姿带小误差
    msg.initialGuessY = 0.1;
    msg.initialGuessYaw = 0.01;

    // 假设mapOpt中记录迭代次数的变量为iterationCount（需根据实际代码调整）
    mapOpt.mapOptiProcess(msg);
    EXPECT_LE(mapOpt.iterationCount, 50);  // 迭代次数≤50

    // 验证deltaR和deltaT满足提前终止条件
    float deltaR = fabs(mapOpt.transformTobeMapped[2]);  // yaw角变化
    float deltaT = sqrt(pow(mapOpt.transformTobeMapped[3], 2) + pow(mapOpt.transformTobeMapped[4], 2));
    EXPECT_LT(deltaR * 180 / M_PI, 0.05);  // 角度<0.05°
    EXPECT_LT(deltaT, 0.05);  // 平移<0.05m
}

// 5. scan-to-map 优化（退化处理）测试
TEST(OptimizationTest, DegenerateHandling) {
    mapOptimization mapOpt;

    // 构造退化特征点（特征值<阈值，如共线点）
    pcl::PointCloud<PointType>::Ptr cornerCloud(new pcl::PointCloud<PointType>());
    pcl::PointCloud<PointType>::Ptr surfCloud(new pcl::PointCloud<PointType>());
    for (int i = 0; i < 200; i++) {  // 共线点（x轴）
        PointType pt;
        pt.x = i * 0.1; pt.y = 0; pt.z = 0;
        cornerCloud->points.push_back(pt);
        surfCloud->points.push_back(pt);
    }

    // 封装消息并执行优化
    lio_sam_offline::cloud_info msg;
    pcl::toROSMsg(*cornerCloud, msg.cloud_corner);
    pcl::toROSMsg(*surfCloud, msg.cloud_surface);
    msg.header.stamp = ros::Time::now();
    msg.odomAvailable = true;

    // 记录优化前后位姿，验证是否应用matP修正
    float prePose[6];
    memcpy(prePose, mapOpt.transformTobeMapped, 6 * sizeof(float));
    mapOpt.mapOptiProcess(msg);

    // 验证退化标志被触发且matP非零
    EXPECT_TRUE(mapOpt.isDegenerate);
    EXPECT_NE(mapOpt.matP.at<float>(0,0), 0);  // 检查修正矩阵非零

    // 验证位姿误差无激增（变化量<0.5m或5°）
    float deltaR = fabs(mapOpt.transformTobeMapped[2] - prePose[2]);
    float deltaT = sqrt(pow(mapOpt.transformTobeMapped[3] - prePose[3], 2) + 
                       pow(mapOpt.transformTobeMapped[4] - prePose[4], 2));
    EXPECT_LT(deltaR * 180 / M_PI, 5.0);
    EXPECT_LT(deltaT, 0.5);
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    ros::init(argc, argv, "feature_optimization_test");
    return RUN_ALL_TESTS();
}