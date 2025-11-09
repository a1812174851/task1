#include <gtest/gtest.h>
#include <ros/ros.h>
#include <boost/filesystem.hpp>
#include <thread>
#include <chrono>
#include "offline_util.h"
#include "mapOptmization.h"
#include "imagePro.h"
#include "lio_sam_offline/cloud_info.h"

// 全局变量用于参数覆盖(ROS)测试
bool g_mapFileGenerated = false;
std::string g_pcdDirectory;

// 全局变量用于程序退出测试
bool g_rosShutdownCalled = false;

// 重载ros::shutdown()用于程序退出测试
namespace ros {
    void shutdown() {
        g_rosShutdownCalled = true;
    }
}

// 1. 参数覆盖(CMake)测试：验证numberOfCores被CMake参数覆盖
TEST(ParamOverrideTest, CMakeParamOverride) {
    ros::init({}, "cmake_param_test");
    ros::NodeHandle nh("~");

    ParamServer paramServer;

    // 验证CMake参数-DnumberOfCores=8是否覆盖默认值16
    EXPECT_EQ(paramServer.numberOfCores, 8) 
        << "CMake参数未正确覆盖numberOfCores，预期8";
}

// 2. 参数覆盖(ROS)测试：验证savePCD被roslaunch参数覆盖
TEST(ParamOverrideTest, ROSParamOverride) {
    ros::init({}, "ros_param_test");
    ros::NodeHandle nh("~");

    // 模拟roslaunch设置参数savePCD:=false
    nh.setParam("lio_sam_offline/savePCD", false);
    nh.setParam("lio_sam_offline/pcdDirectory", "/tmp/test_pcd_ros/");
    g_pcdDirectory = "/tmp/test_pcd_ros/";

    // 初始化参数服务器和地图优化器
    ParamServer paramServer;
    mapOptimization mapOpt;

    // 验证参数被覆盖
    EXPECT_FALSE(paramServer.savePCD) << "ROS参数未正确覆盖savePCD，预期false";

    // 模拟保存地图操作
    mapOpt.save_map();

    // 验证地图文件未生成
    EXPECT_FALSE(boost::filesystem::exists(g_pcdDirectory)) 
        << "savePCD=false时仍生成了地图文件目录";

    // 清理临时目录
    if (boost::filesystem::exists(g_pcdDirectory)) {
        boost::filesystem::remove_all(g_pcdDirectory);
    }
}

// 3. 程序退出(正常流程)测试：验证savemap触发shutdown且无内存泄漏
TEST(ProgramExitTest, NormalExitWithSaveMap) {
    int argc = 0;
    char**argv = nullptr;
    ros::init(argc, argv, "normal_exit_test");

    // 初始化组件
    ImageProjection imgPro;
    mapOptimization mapOpt;

    // 模拟PCD遍历完成，设置savemap=true
    imgPro.savemap = true;

    // 执行主循环逻辑
    imgPro.readPCD();  // 模拟读取完成
    mapOpt.save_map(); // 触发保存地图

    // 验证ros::shutdown()被调用
    EXPECT_TRUE(g_rosShutdownCalled) << "savemap=true未触发ros::shutdown()";

    // 内存泄漏检测需通过valgrind运行，此处仅验证流程
    SUCCEED() << "程序正常退出流程验证通过，内存泄漏需通过valgrind进一步检测";
}

int main(int argc, char **argv) {
    testing::InitGoogleTest(&argc, argv);
    // 启动ROS线程处理回调
    std::thread rosThread([](){ 
        while (ros::ok()) {
            ros::spinOnce();
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });
    int result = RUN_ALL_TESTS();
    rosThread.join();
    return result;
}