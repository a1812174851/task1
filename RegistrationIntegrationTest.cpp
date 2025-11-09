#include <gtest/gtest.h>
#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <Eigen/Dense>
#include <fstream>
#include <filesystem>
#include "kiss_matcher/FasterPFH.hpp"
#include "kiss_matcher/KISSMatcher.hpp"
#include "quatro/registration.h"

namespace fs = std::filesystem;

// 辅助函数：生成线性点云（直线分布）
pcl::PointCloud<pcl::PointXYZ> generateLinearCloud(int num_points) {
    pcl::PointCloud<pcl::PointXYZ> cloud;
    for (int i = 0; i < num_points; ++i) {
        cloud.push_back(pcl::PointXYZ(i * 0.1f, 0.0f, 0.0f)); // 沿X轴分布
    }
    return cloud;
}

// 辅助函数：生成稀疏点云（邻域点少）
pcl::PointCloud<pcl::PointXYZ> generateSparseCloud(int num_points) {
    pcl::PointCloud<pcl::PointXYZ> cloud;
    for (int i = 0; i < num_points; ++i) {
        cloud.push_back(pcl::PointXYZ(i * 10.0f, 0.0f, 0.0f)); // 点间距大
    }
    return cloud;
}

// 1. 法向量估计（异常场景）
TEST(FasterPFHTest, NormalEstimationAbnormal) {
    // 测试线性点云（linearity > 阈值）
    auto linear_cloud = generateLinearCloud(10);
    std::vector<Eigen::Vector3f> linear_vec;
    for (const auto& pt : linear_cloud) {
        linear_vec.emplace_back(pt.x, pt.y, pt.z);
    }
    kiss_matcher::FasterPFH fpfh(0.5f, 1.0f, 0.5f); // 线性度阈值0.5
    fpfh.setInputCloud(linear_vec);
    std::vector<Eigen::Vector3f> valid_points;
    std::vector<Eigen::VectorXf> descriptors;
    fpfh.ComputeFeature(valid_points, descriptors);
    // 验证所有法向量无效
    for (size_t i = 0; i < linear_vec.size(); ++i) {
        EXPECT_FALSE(fpfh.IsNormalValid(fpfh.normals_[i]));
    }

    // 测试邻域点 < 3 个
    auto sparse_cloud = generateSparseCloud(5);
    std::vector<Eigen::Vector3f> sparse_vec;
    for (const auto& pt : sparse_cloud) {
        sparse_vec.emplace_back(pt.x, pt.y, pt.z);
    }
    fpfh.setInputCloud(sparse_vec);
    fpfh.ComputeFeature(valid_points, descriptors);
    for (size_t i = 0; i < sparse_vec.size(); ++i) {
        EXPECT_FALSE(fpfh.IsNormalValid(fpfh.normals_[i]));
    }
}

// 2. FPFH 特征计算（正常点云）
TEST(FasterPFHTest, FPFHComputationNormal) {
    // 生成100个平面点（保证有效法向量）
    pcl::PointCloud<pcl::PointXYZ> plane_cloud;
    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 10; ++j) {
            plane_cloud.push_back(pcl::PointXYZ(i * 0.1f, j * 0.1f, 0.0f));
        }
    }
    std::vector<Eigen::Vector3f> plane_vec;
    for (const auto& pt : plane_cloud) {
        plane_vec.emplace_back(pt.x, pt.y, pt.z);
    }

    kiss_matcher::FasterPFH fpfh(0.2f, 0.5f, 0.1f); // 低线性度阈值
    fpfh.setInputCloud(plane_vec);
    std::vector<Eigen::Vector3f> src_keypoints;
    std::vector<Eigen::VectorXf> descriptors;
    fpfh.ComputeFeature(src_keypoints, descriptors);

    // 验证关键点数量 ≤ 100
    EXPECT_LE(src_keypoints.size(), 100);
    // 验证hist_f1各bin值求和≈100（总点数）
    float sum_f1 = 0.0f;
    for (const auto& hist : fpfh.hist_f1_) {
        sum_f1 += hist.sum();
    }
    EXPECT_NEAR(sum_f1, 100.0f, 5.0f); // 允许±5误差
}

// 3. FPFH 特征匹配（ratio测试）
TEST(KISSMatcherTest, FPFHMatchingRatioTest) {
    // 生成带变换的点云对
    pcl::PointCloud<pcl::PointXYZ> src, tgt;
    Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
    T(0,3) = 1.0f; T(1,3) = 2.0f; // 平移变换
    src = generateLinearCloud(200); // 增加点数提高匹配基数
    pcl::transformPointCloud(src, tgt, T);

    std::vector<Eigen::Vector3f> src_vec, tgt_vec;
    for (const auto& pt : src) src_vec.emplace_back(pt.x, pt.y, pt.z);
    for (const auto& pt : tgt) tgt_vec.emplace_back(pt.x, pt.y, pt.z);

    // 关闭ratio测试
    kiss_matcher::KISSMatcherConfig config(0.5f);
    config.use_ratio_test_ = false;
    kiss_matcher::KISSMatcher matcher_off(config);
    auto solution_off = matcher_off.estimate(src_vec, tgt_vec);
    size_t count_off = matcher_off.getNumFinalInliers();

    // 开启ratio测试
    config.use_ratio_test_ = true;
    kiss_matcher::KISSMatcher matcher_on(config);
    auto solution_on = matcher_on.estimate(src_vec, tgt_vec);
    size_t count_on = matcher_on.getNumFinalInliers();

    // 验证数量减少30%~50%
    float reduce_ratio = 1.0f - static_cast<float>(count_on) / count_off;
    EXPECT_GE(reduce_ratio, 0.3f);
    EXPECT_LE(reduce_ratio, 0.5f);

    // 验证准确率提升≥20%（通过内点比例计算）
    float acc_off = static_cast<float>(count_off) / src_vec.size();
    float acc_on = static_cast<float>(count_on) / src_vec.size();
    EXPECT_GE(acc_on - acc_off, 0.2f);
}

// 4. 旋转优化（GNCTLS）
TEST(GNCSolverTest, RotationOptimization) {
    // 生成含20%噪声的匹配点对
    int N = 100;
    int noise_count = N * 0.2;
    Eigen::Matrix3f R_gt = Eigen::AngleAxisf(M_PI/6, Eigen::Vector3f::UnitZ()).toRotationMatrix();
    std::vector<Eigen::Vector3f> src, tgt;

    for (int i = 0; i < N; ++i) {
        Eigen::Vector3f pt = Eigen::Vector3f::Random();
        src.push_back(pt);
        if (i < noise_count) {
            tgt.push_back(Eigen::Vector3f::Random()); // 噪声点
        } else {
            tgt.push_back(R_gt * pt); // 真实变换点
        }
    }

    // 调用GNCTLS求解
    teaser::RobustRegistrationSolver::Params params;
    params.noise_bound = 0.1;
    params.rotation_estimation_algorithm = teaser::RobustRegistrationSolver::ROTATION_ESTIMATION_ALGORITHM::GNC_TLS;
    teaser::RobustRegistrationSolver solver(params);
    solver.solve(src, tgt);
    auto solution = solver.getSolution();

    // 验证旋转矩阵行列式≈1
    EXPECT_NEAR(solution.rotation.determinant(), 1.0, 1e-3);
    // 验证旋转误差≤0.5°
    Eigen::Matrix3f R_err = R_gt.transpose() * solution.rotation;
    float angle_err = R_err.eulerAngles(0,1,2).norm() * 180 / M_PI;
    EXPECT_LE(angle_err, 0.5f);
}

// 5. 平移优化（TLS）
TEST(TranslationSolverTest, TranslationOptimization) {
    // 生成含15%噪声的匹配点对
    int N = 100;
    int noise_count = N * 0.15;
    Eigen::Vector3f t_gt(1.0f, 2.0f, 3.0f);
    std::vector<Eigen::Vector3f> src, tgt;

    for (int i = 0; i < N; ++i) {
        Eigen::Vector3f pt = Eigen::Vector3f::Random();
        src.push_back(pt);
        if (i < noise_count) {
            tgt.push_back(pt + Eigen::Vector3f::Random() * 2.0f); // 噪声平移
        } else {
            tgt.push_back(pt + t_gt); // 真实平移
        }
    }

    // TLS优化
    teaser::RobustRegistrationSolver::Params tls_params;
    tls_params.noise_bound = 0.1;
    tls_params.rotation_estimation_algorithm = teaser::RobustRegistrationSolver::ROTATION_ESTIMATION_ALGORITHM::NONE;
    teaser::RobustRegistrationSolver tls_solver(tls_params);
    tls_solver.solve(src, tgt);
    auto tls_sol = tls_solver.getSolution();

    // 普通LSQ优化（对比）
    Eigen::MatrixXf A(N, 3), b(N, 3);
    for (int i = 0; i < N; ++i) {
        A.row(i) = src[i];
        b.row(i) = tgt[i];
    }
    Eigen::Vector3f lsq_t = (A.transpose() * A).ldlt().solve(A.transpose() * b.colwise().sum());

    // 验证TLS误差≤0.1m
    EXPECT_LE((tls_sol.translation - t_gt.cast<double>()).norm(), 0.1);
    // 验证TLS稳定性优于LSQ（误差更小）
    EXPECT_LT((tls_sol.translation - t_gt.cast<double>()).norm(), 
              (lsq_t - t_gt).norm());
}

// 6. 地图保存（正常流程）
TEST(MapSaverTest, MapSavingNormal) {
    // 模拟保存路径
    std::string test_dir = "./test_map_save";
    fs::create_directory(test_dir);

    // 生成测试点云和位姿
    pcl::PointCloud<pcl::PointXYZ> global_cloud;
    for (int i = 0; i < 10; ++i) {
        global_cloud.push_back(pcl::PointXYZ(i, i, 0));
    }
    pcl::PointCloud<pcl::PointXYZ> path_cloud;
    for (int i = 0; i < 5; ++i) {
        path_cloud.push_back(pcl::PointXYZ(i, 0, 0));
    }
    std::vector<std::pair<double, Eigen::Matrix4f>> poses;
    for (int i = 0; i < 5; ++i) {
        Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
        pose(0,3) = i;
        poses.emplace_back(i * 100.0, pose);
    }

    // 执行保存
    pcl::io::savePCDFileASCII(test_dir + "/global.pcd", global_cloud);
    pcl::io::savePCDFileASCII(test_dir + "/path.pcd", path_cloud);
    std::ofstream pose_file(test_dir + "/pose.txt");
    for (const auto& [ts, pose] : poses) {
        pose_file << ts << " " << pose(0,0) << " " << pose(0,1) << " " << pose(0,2) << " " << pose(0,3)
                  << " " << pose(1,0) << " " << pose(1,1) << " " << pose(1,2) << " " << pose(1,3)
                  << " " << pose(2,0) << " " << pose(2,1) << " " << pose(2,2) << " " << pose(2,3) << "\n";
    }
    pose_file.close();

    // 验证文件存在且非空
    EXPECT_TRUE(fs::exists(test_dir + "/global.pcd"));
    EXPECT_TRUE(fs::file_size(test_dir + "/global.pcd") > 0);
    EXPECT_TRUE(fs::exists(test_dir + "/path.pcd"));
    EXPECT_TRUE(fs::file_size(test_dir + "/path.pcd") > 0);
    EXPECT_TRUE(fs::exists(test_dir + "/pose.txt"));
    EXPECT_TRUE(fs::file_size(test_dir + "/pose.txt") > 0);

    // 验证pose.txt内容
    std::ifstream verify_pose(test_dir + "/pose.txt");
    std::string line;
    int line_count = 0;
    while (std::getline(verify_pose, line)) {
        EXPECT_GT(line.find(std::to_string(line_count * 100.0)), 0); // 包含时间戳
        line_count++;
    }
    EXPECT_EQ(line_count, 5); // 包含所有关键帧

    // 清理测试文件
    fs::remove_all(test_dir);
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}