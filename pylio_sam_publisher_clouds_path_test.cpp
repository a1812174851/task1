#include <gtest/gtest.h>
#include <thread>
#include <chrono>
#include <vector>
#include <cmath>
#include <Eigen/Dense>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <pcl/filters/voxel_grid.h>
#include "imagePro.h"
#include "mapOptmization.h"
#include "lio_sam/offlineMapping.h"
#include "lio_sam/offlineEstimator.h"
#include "ros/include/tictoc.hpp"

// 1. 线程数性能测试（CPU核心数）
TEST(ImageProjection, ThreadPerformance) {
    ImageProjection imgPro;
    pcl::PointCloud<PointXYZIRT>::Ptr testCloud(new pcl::PointCloud<PointXYZIRT>());
    pcl::io::loadPCDFile("test_data/sample.pcd", *testCloud);
    imgPro.laserCloudIn = testCloud;

    int originalThreads = omp_get_max_threads();
    
    // 8线程测试
    omp_set_num_threads(8);
    auto start8 = std::chrono::high_resolution_clock::now();
    imgPro.projectPointCloud();
    auto end8 = std::chrono::high_resolution_clock::now();
    double time8 = std::chrono::duration<double>(end8 - start8).count();

    // 16线程测试
    omp_set_num_threads(16);
    auto start16 = std::chrono::high_resolution_clock::now();
    imgPro.projectPointCloud();
    auto end16 = std::chrono::high_resolution_clock::now();
    double time16 = std::chrono::duration<double>(end16 - start16).count();

    // 验证耗时减少40%~50%
    double reductionRatio = (time8 - time16) / time8;
    EXPECT_GE(reductionRatio, 0.4);
    EXPECT_LE(reductionRatio, 0.5);

    omp_set_num_threads(originalThreads);
}

// 2. 体素滤波测试
TEST(VoxelFilter, PointReduction) {
    ImageProjection imgPro;
    pcl::PointCloud<PointType>::Ptr originalCloud(new pcl::PointCloud<PointType>());
    pcl::io::loadPCDFile("test_data/original.pcd", *originalCloud);
    int originalSize = originalCloud->size();

    // 设置体素滤波参数
    imgPro.downSizeFilter.setLeafSize(0.4f, 0.4f, 0.4f);
    imgPro.downSizeFilter.setInputCloud(originalCloud);
    pcl::PointCloud<PointType>::Ptr filteredCloud(new pcl::PointCloud<PointType>());
    imgPro.downSizeFilter.filter(*filteredCloud);
    int filteredSize = filteredCloud->size();

    // 验证点云减少60%~70%
    double reductionRatio = 1.0 - (double)filteredSize / originalSize;
    EXPECT_GE(reductionRatio, 0.6);
    EXPECT_LE(reductionRatio, 0.7);

    // 验证平面结构保留
    int planePoints = 0;
    for (const auto& pt : *filteredCloud) {
        if (fabs(pt.z) < 0.1) planePoints++;
    }
    EXPECT_GT((double)planePoints / filteredSize, 0.5);
}

// 3. 优化频率测试
TEST(Mapping, OptimizationFrequency) {
    OfflineMapping mapper;
    mapper.mappingProcessInterval = 0.15;
    std::atomic<bool> running(true);
    std::vector<double> frequencies;

    // 模拟优化线程
    std::thread optThread([&]() {
        auto lastTime = std::chrono::high_resolution_clock::now();
        while (running) {
            mapper.mapOptiProcess();
            auto currentTime = std::chrono::high_resolution_clock::now();
            double interval = std::chrono::duration<double>(currentTime - lastTime).count();
            frequencies.push_back(1.0 / interval);
            lastTime = currentTime;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });

    // 运行10秒
    std::this_thread::sleep_for(std::chrono::seconds(10));
    running = false;
    optThread.join();

    // 验证频率6~7Hz
    for (double freq : frequencies) {
        EXPECT_GE(freq, 6.0);
        EXPECT_LE(freq, 7.0);
    }
}

// 4. 平移误差计算测试
double calculateTranslationError(const Eigen::Vector3d& truePose, const Eigen::Vector3d& estimatedPose) {
    return (truePose - estimatedPose).norm();
}

TEST(PoseError, Translation) {
    Eigen::Vector3d truePose(100.0, 200.0, 0.0);
    Eigen::Vector3d estimatedPose(100.05, 200.03, 0.0);
    double error = calculateTranslationError(truePose, estimatedPose);
    EXPECT_NEAR(error, 0.058, 0.001);
}

// 5. 旋转误差计算测试
double calculateYawError(double trueYaw, double estimatedYaw) {
    double radError = fabs(trueYaw - estimatedYaw);
    return radError * 180.0 / M_PI;
}

TEST(PoseError, Rotation) {
    double trueYaw = 1.57;
    double estimatedYaw = 1.59;
    double radError = fabs(trueYaw - estimatedYaw);
    double degError = calculateYawError(trueYaw, estimatedYaw);
    EXPECT_NEAR(radError, 0.02, 0.001);
    EXPECT_NEAR(degError, 1.15, 0.01);
}

// 6. 多传感器融合测试
double calculatePoseStd(const std::vector<Eigen::Vector3d>& poses) {
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    for (const auto& p : poses) mean += p;
    mean /= poses.size();

    Eigen::Vector3d var = Eigen::Vector3d::Zero();
    for (const auto& p : poses) var += (p - mean).cwiseAbs2();
    var /= poses.size();
    return var.norm();
}

TEST(SensorFusion, PoseStd) {
    OfflineEstimator estimator;
    
    // 单PCD输入测试
    std::vector<Eigen::Vector3d> pcdPoses;
    estimator.inputSource = "PCD";
    for (int i = 0; i < 100; ++i) {
        estimator.processFrame();
        pcdPoses.push_back(estimator.getCurrentPose().block<3,1>(0,3));
    }
    double pcdStd = calculatePoseStd(pcdPoses);

    // 多传感器输入测试
    std::vector<Eigen::Vector3d> fusionPoses;
    estimator.inputSource = "PCD+IMU+GPS";
    for (int i = 0; i < 100; ++i) {
        estimator.processFrame();
        fusionPoses.push_back(estimator.getCurrentPose().block<3,1>(0,3));
    }
    double fusionStd = calculatePoseStd(fusionPoses);

    // 验证标准差降低30%
    double reductionRatio = (pcdStd - fusionStd) / pcdStd;
    EXPECT_GE(reductionRatio, 0.3);
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}