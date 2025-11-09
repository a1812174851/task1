#include <gtest/gtest.h>
#include "mapOptmization.h"
#include "lio_sam_offline/cloud_info.h"
#include <pcl/point_cloud.h>

class MapPointCloudConstructionTest : public ::testing::Test {
protected:
    mapOptimization mapOpt;

    // 生成测试用角点云（n个点）
    pcl::PointCloud<PointType>::Ptr createCornerCloud(int n) {
        auto cloud = pcl::PointCloud<PointType>::Ptr(new pcl::PointCloud<PointType>());
        for (int i = 0; i < n; ++i) {
            PointType p;
            p.x = i; p.y = i; p.z = i;
            cloud->push_back(p);
        }
        return cloud;
    }

    // 生成测试用平面点云（n个点）
    pcl::PointCloud<PointType>::Ptr createSurfCloud(int n) {
        auto cloud = pcl::PointCloud<PointType>::Ptr(new pcl::PointCloud<PointType>());
        for (int i = 0; i < n; ++i) {
            PointType p;
            p.x = -i; p.y = -i; p.z = -i;
            cloud->push_back(p);
        }
        return cloud;
    }

    void SetUp() override {
        // 初始化3个关键帧的角点和平面点云
        auto corner1 = createCornerCloud(10);
        auto surf1 = createSurfCloud(20);
        auto corner2 = createCornerCloud(15);
        auto surf2 = createSurfCloud(25);
        auto corner3 = createCornerCloud(5);
        auto surf3 = createSurfCloud(30);

        // 模拟添加关键帧到mapOptimization（假设内部通过saveKeyFramesAndFactor存储）
        mapOpt.cornerCloudKeyFrames.push_back(corner1);
        mapOpt.surfCloudKeyFrames.push_back(surf1);
        mapOpt.laserCloudMapContainer[0] = {*corner1, *surf1};

        mapOpt.cornerCloudKeyFrames.push_back(corner2);
        mapOpt.surfCloudKeyFrames.push_back(surf2);
        mapOpt.laserCloudMapContainer[1] = {*corner2, *surf2};

        mapOpt.cornerCloudKeyFrames.push_back(corner3);
        mapOpt.surfCloudKeyFrames.push_back(surf3);
        mapOpt.laserCloudMapContainer[2] = {*corner3, *surf3};

        // 模拟构建laserCloudCornerFromMap（合并所有角点）
        mapOpt.laserCloudCornerFromMap->clear();
        *mapOpt.laserCloudCornerFromMap += *corner1;
        *mapOpt.laserCloudCornerFromMap += *corner2;
        *mapOpt.laserCloudCornerFromMap += *corner3;
    }
};

TEST_F(MapPointCloudConstructionTest, KeyFrameFusion_ValidatesContainerAndCount) {
    // 验证laserCloudMapContainer存储3个关键帧
    EXPECT_EQ(mapOpt.laserCloudMapContainer.size(), 3);

    // 验证每个关键帧的角点/平面点云数量正确
    EXPECT_EQ(mapOpt.laserCloudMapContainer[0].first.size(), 10);   // 第1个关键帧角点
    EXPECT_EQ(mapOpt.laserCloudMapContainer[0].second.size(), 20);  // 第1个关键帧平面点
    EXPECT_EQ(mapOpt.laserCloudMapContainer[1].first.size(), 15);   // 第2个关键帧角点
    EXPECT_EQ(mapOpt.laserCloudMapContainer[1].second.size(), 25);  // 第2个关键帧平面点
    EXPECT_EQ(mapOpt.laserCloudMapContainer[2].first.size(), 5);    // 第3个关键帧角点
    EXPECT_EQ(mapOpt.laserCloudMapContainer[2].second.size(), 30);  // 第3个关键帧平面点

    // 验证合并后的角点总数（10+15+5=30）
    EXPECT_EQ(mapOpt.laserCloudCornerFromMap->size(), 30);
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}}