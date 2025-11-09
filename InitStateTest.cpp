#include <gtest/gtest.h>
#include "mapOptimization.h"
#include "lio_sam_offline/cloud_info.h"
#include <pcl/point_cloud.h>

// 测试fixture，用于初始化测试环境
class MapOptimizationTest : public ::testing::Test {
protected:
    mapOptimization mapOpt;
    lio_sam_offline::cloud_info cloudInfo;

    void SetUp() override {
        // 初始化cloudInfo中的IMU初始姿态值
        cloudInfo.imuRollInit = 0.1f;   // 示例值
        cloudInfo.imuPitchInit = 0.2f;  // 示例值
        cloudInfo.imuYawInit = 0.3f;    // 示例值

        // 确保cloudKeyPoses3D为空（初始状态应为空）
        ASSERT_TRUE(mapOpt.cloudKeyPoses3D->points.empty());
    }
};

// 测试场景：首次启动时（cloudKeyPoses3D为空），验证transformTobeMapped被设为IMU初始姿态
TEST_F(MapOptimizationTest, UpdateInitialGuess_CloudKeyPoses3DEmpty_SetsIMUInitPose) {
    // 调用待测试方法
    mapOpt.updateInitialGuess();

    // 验证transformTobeMapped的姿态部分是否正确设置
    EXPECT_NEAR(mapOpt.transformTobeMapped[0], cloudInfo.imuRollInit, 1e-6);   // roll
    EXPECT_NEAR(mapOpt.transformTobeMapped[1], cloudInfo.imuPitchInit, 1e-6); // pitch
    EXPECT_NEAR(mapOpt.transformTobeMapped[2], cloudInfo.imuYawInit, 1e-6);   // yaw
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}