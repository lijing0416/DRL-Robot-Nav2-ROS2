import time
import rclpy
from ros_nodes import (
    ScanSubscriber,
    OdomSubscriber,
    ResetWorldClient,
    SetModelStateClient,
    CmdVelPublisher,
    MarkerPublisher,
    PhysicsClient,
    SensorSubscriber,
)
import numpy as np
from geometry_msgs.msg import Pose, Twist
from squaternion import Quaternion
from gazebo_msgs.msg import ModelStates

class ROS_env:
    def __init__(
        self,
        init_target_distance=2.0,
        target_dist_increase=0.001,
        max_target_dist=8.0,
        target_reached_delta=0.5,
        collision_delta=0.4,
        args=None,
    ):
        rclpy.init(args=args)
        self.cmd_vel_publisher = CmdVelPublisher()
        self.scan_subscriber = ScanSubscriber()
        self.odom_subscriber = OdomSubscriber()
        self.robot_state_publisher = SetModelStateClient()
        self.world_reset = ResetWorldClient()
        self.physics_client = PhysicsClient()
        self.publish_target = MarkerPublisher()
        self.element_positions = [
            [-2.93, 3.17],
            [2.86, -3.0],
            [-2.77, -0.96],
            [2.83, 2.93],
        ]
        self.sensor_subscriber = SensorSubscriber()
        self.target_dist = init_target_distance
        self.target_dist_increase = target_dist_increase
        self.max_target_dist = max_target_dist
        self.target_reached_delta = target_reached_delta
        self.collision_delta = collision_delta
        self.target = self.set_target_position([0.0, 0.0])
        self.robot_model_name = "turtlebot3_burger"
        print(f"Robot model set to: {self.robot_model_name}")
        self.last_distance = None

    def step(self, lin_velocity=0.0, ang_velocity=0.1):
        self.cmd_vel_publisher.publish_cmd_vel(lin_velocity, ang_velocity)
        self.physics_client.unpause_physics()
        time.sleep(0.1)
        rclpy.spin_once(self.sensor_subscriber)
        self.physics_client.pause_physics()

        (
            latest_scan,
            latest_position,
            latest_orientation,
        ) = self.sensor_subscriber.get_latest_sensor()

        distance, cos, sin, _ = self.get_dist_sincos(
            latest_position, latest_orientation
        )
        collision = self.check_collision(latest_scan)
        goal = self.check_target(distance, collision)
        action = [lin_velocity, ang_velocity]
        reward = self.get_reward(goal, collision, action, latest_scan, distance)

        return latest_scan, distance, cos, sin, collision, goal, action, reward

    def reset(self):
        # 1. 先重置世界
        self.world_reset.reset_world()
        time.sleep(1.0)  # <-- 等 Gazebo 真正完成重置

        # 2. 暂时解除物理暂停，保证 set_state 能生效
        self.physics_client.unpause_physics()
        time.sleep(0.2)

        # 3. 停止小车运动
        self.cmd_vel_publisher.publish_cmd_vel(0.0, 0.0)

        # 4. 重置障碍物 + 小车位置 + 目标
        self.element_positions = [
            [-2.93, 3.17],
            [2.86, -3.0],
            [-2.77, -0.96],
            [2.83, 2.93],
        ]
        self.set_positions()
        self.publish_target.publish(self.target[0], self.target[1])

        # 5. 再暂停仿真
        self.physics_client.pause_physics()

        # 6. 获取最新状态
        latest_scan, distance, cos, sin, _, _, action, reward = self.step(
            lin_velocity=0.0, ang_velocity=0.0
        )
        return latest_scan, distance, cos, sin, False, False, [0.0, 0.0], reward


    def eval(self, scenario):
        self.cmd_vel_publisher.publish_cmd_vel(0.0, 0.0)

        self.target = [scenario[-1].x, scenario[-1].y]
        self.publish_target.publish(self.target[0], self.target[1])

        for element in scenario[:-1]:
            self.set_position(element.name, element.x, element.y, element.angle)

        self.physics_client.unpause_physics()
        time.sleep(1)
        latest_scan, distance, cos, sin, _, _, a, reward = self.step(
            lin_velocity=0.0, ang_velocity=0.0
        )
        return latest_scan, distance, cos, sin, False, False, a, reward

    def set_target_position(self, robot_position):
        pos = False
        while not pos:
            x = np.clip(
                robot_position[0]
                + np.random.uniform(-self.target_dist, self.target_dist),
                -4.0,
                4.0,
            )
            y = np.clip(
                robot_position[1]
                + np.random.uniform(-self.target_dist, self.target_dist),
                -4.0,
                4.0,
            )
            pos = self.check_position(x, y, 1.2)
        self.element_positions.append([x, y])
        print("Target position set to: "f"{x:.2f}, {y:.2f}")
        return [x, y]

    def set_random_position(self, name):
        angle = np.random.uniform(-np.pi, np.pi)
        pos = False
        while not pos:
            x = np.random.uniform(-4.0, 4.0)
            y = np.random.uniform(-4.0, 4.0)
            pos = self.check_position(x, y, 1.8)
        self.element_positions.append([x, y])
        self.set_position(name, x, y, angle)

    def set_robot_position(self):
        angle = np.random.uniform(-np.pi, np.pi)
        pos = False
        while not pos:
            x = np.random.uniform(-4.0, 4.0)
            y = np.random.uniform(-4.0, 4.0)
            pos = self.check_position(x, y, 1.8)
        model_name = getattr(self, "robot_model_name", "turtlebot3_burger")
        self.set_position(model_name, x, y, angle)
        print("Robot position set to: "f"{x:.2f}, {y:.2f}")
        self.element_positions.append([x, y])
        return x, y

    def set_position(self, name, x, y, angle):
        quaternion = Quaternion.from_euler(0.0, 0.0, angle)
        pose = Pose()
        pose.position.x = x
        pose.position.y = y
        pose.position.z = 0.0
        pose.orientation.x = quaternion.x
        pose.orientation.y = quaternion.y
        pose.orientation.z = quaternion.z
        pose.orientation.w = quaternion.w

        # 尝试设置位置
        success = self.robot_state_publisher.set_state(name, pose)
        if not success:
            # 再重试一次，并在失败时记录
            time.sleep(0.1)
            success = self.robot_state_publisher.set_state(name, pose)
            if not success:
                print(f"[WARN] set_position failed for {name} -> ({x:.2f}, {y:.2f}, {angle:.2f})")
        else:
            print(f"Set {name} to ({x:.2f}, {y:.2f}, {angle:.2f}) succeeded")

    def set_positions(self):
        for i in range(4, 8):
            name = "obstacle" + str(i + 1)
            self.set_random_position(name)

        robot_position = self.set_robot_position()
        self.target = self.set_target_position(robot_position)

    def check_position(self, x, y, min_dist):
        pos = True
        for element in self.element_positions:
            distance_vector = [element[0] - x, element[1] - y]
            distance = np.linalg.norm(distance_vector)
            if distance < min_dist:
                pos = False
        return pos

    def check_collision(self, laser_scan):
        if min(laser_scan) < self.collision_delta:
            return True
        return False

    def check_target(self, distance, collision):
        if distance < self.target_reached_delta and not collision:
            self.target_dist += self.target_dist_increase
            if self.target_dist > self.max_target_dist:
                self.target_dist = self.max_target_dist
            return True
        return False

    def get_dist_sincos(self, odom_position, odom_orientation):
        # Calculate robot heading from odometry data
        odom_x = odom_position.x
        odom_y = odom_position.y
        quaternion = Quaternion(
            odom_orientation.w,
            odom_orientation.x,
            odom_orientation.y,
            odom_orientation.z,
        )
        euler = quaternion.to_euler(degrees=False)
        angle = round(euler[2], 4)
        pose_vector = [np.cos(angle), np.sin(angle)]
        goal_vector = [self.target[0] - odom_x, self.target[1] - odom_y]

        distance = np.linalg.norm(goal_vector)
        cos, sin = self.cossin(pose_vector, goal_vector)

        return distance, cos, sin, angle
    
    def get_reward(self, goal, collision, action, laser_scan, distance):
        """
        简单奖励函数：
        - 到达目标：+100
        - 碰撞：-100
        - 向目标靠近奖励：根据距离差
        - 鼓励前进：线速度正向奖励
        - 轻微惩罚离障碍太近（可选）
        """
        if goal:
            print("Goal reached!")
            return 100.0
        if collision:
            print("Collision occurred!")
            return -100.0

        # 初始化 last_distance（第一次调用时）
        if self.last_distance is None:
            self.last_distance = distance

        # 靠近目标的奖励
        progress_reward = self.last_distance - distance
        self.last_distance = distance

        # 前进速度奖励
        move_reward = 0.5 * action[0]  # 可以调整比例

        # 离障碍太近轻微惩罚（可选）
        center_scan = np.mean(laser_scan[len(laser_scan)//3 : 2*len(laser_scan)//3])
        safe_penalty = 0.0
        if center_scan < 0.2:  # 太近才惩罚
            safe_penalty = 5

        # 总奖励
        reward = move_reward + progress_reward*10 - safe_penalty
        return reward



    @staticmethod
    def cossin(vec1, vec2):
        vec1 = vec1 / np.linalg.norm(vec1)
        vec2 = vec2 / np.linalg.norm(vec2)
        cos = np.dot(vec1, vec2)
        sin = np.cross(vec1, vec2).item()

        return cos, sin
    
