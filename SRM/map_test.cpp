#include <gtest/gtest.h>
#include "pose_graph_manager.h"  // 假设包含关键帧筛选逻辑
#include "pose_graph_node.h"
#include <Eigen/Dense>

// 测试夹具：初始化关键帧筛选所需的参数和对象
class KeyFrameFilterTest : public ::testing::Test {
protected:
    PoseGraphManager manager;  // 假设包含checkIfKeyframe（关键帧筛选逻辑）
    PoseGraphNode last_keyframe;  // 上一关键帧
    PoseGraphNode current_frame;  // 当前帧

    void SetUp() override {
        // 初始化阈值（假设关键帧筛选阈值为：距离≥1.0m 或 角度≥0.2rad 时新增关键帧）
        manager.setKeyframeThresholds(1.0f, 0.2f);  // 距离阈值1.0m，角度阈值0.2rad

        // 初始化上一关键帧位姿（假设在原点，角度为0）
        last_keyframe.pose_corrected_ = Eigen::Matrix4d::Identity();
        last_keyframe.timestamp_ = 100.0;  // 时间戳（示例值）

        // 初始化当前帧位姿：距离上一关键帧0.8m（<1.0m），角度差0.1rad（<0.2rad）
        Eigen::Matrix4d current_pose = Eigen::Matrix4d::Identity();
        current_pose(0, 3) = 0.8;  // x方向偏移0.8m（距离=0.8m）
        Eigen::AngleAxisd rot(0.1, Eigen::Vector3d::UnitZ());  // 绕z轴旋转0.1rad
        current_pose.block<3,3>(0,0) = rot.toRotationMatrix();
        current_frame.pose_corrected_ = current_pose;
        current_frame.timestamp_ = 101.0;  // 时间戳（示例值）
    }
};

// 测试场景：距离和角度均小于阈值时，不新增关键帧
TEST_F(KeyFrameFilterTest, DistanceAngleBelowThreshold_ReturnsFalse) {
    // 调用关键帧筛选函数（假设为checkIfKeyframe）
    bool should_add = manager.checkIfKeyframe(current_frame, last_keyframe);

    // 验证结果：不应新增关键帧
    EXPECT_FALSE(should_add);

    // 验证关键帧数量未增加（假设manager内存储关键帧的容器为keyframes_）
    size_t initial_size = manager.keyframes_.size();
    if (should_add) {
        manager.keyframes_.push_back(current_frame);
    }
    EXPECT_EQ(manager.keyframes_.size(), initial_size);  // 数量不变
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}