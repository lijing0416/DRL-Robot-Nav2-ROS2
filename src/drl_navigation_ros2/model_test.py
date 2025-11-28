from SAC.SAC import SAC
from ros_python import ROS_env
from utils import record_eval_positions
import torch
import numpy as np

def test_model(model_path_actor, model_path_critic, nr_eval_episodes=10, max_steps=300):
    """测试已训练模型"""
    # 环境与设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ros = ROS_env()

    # 定义状态与动作维度
    state_dim = 25
    action_dim = 2
    max_action = 1

    # 实例化模型并加载参数
    model = SAC(
        state_dim=state_dim,
        action_dim=action_dim,
        max_action=max_action,
        device=device,
        save_every=100,
        load_model=False,
    )
    model.actor.load_state_dict(torch.load(model_path_actor, map_location=device))
    model.critic.load_state_dict(torch.load(model_path_critic, map_location=device))
    model.actor.eval()
    model.critic.eval()

    # 获取评估场景
    eval_scenarios = record_eval_positions(n_eval_scenarios=nr_eval_episodes)

    print(f"✅ Loaded model from {model_path_actor}")
    print(f"Evaluating {nr_eval_episodes} episodes...\n")

    total_reward = 0
    total_collision = 0
    total_goal = 0

    for i, scenario in enumerate(eval_scenarios):
        latest_scan, distance, cos, sin, collision, goal, a, reward = ros.eval(scenario=scenario)
        episode_reward = 0
        for step in range(max_steps):
            state, terminal = model.prepare_state(latest_scan, distance, cos, sin, collision, goal, a)
            if terminal:
                break
            action = model.get_action(state, add_noise=False)
            a_in = [(action[0] + 1) / 2, action[1] / 2]  # 和训练时一致
            latest_scan, distance, cos, sin, collision, goal, a, reward = ros.step(
                lin_velocity=a_in[0], ang_velocity=a_in[1]
            )
            episode_reward += reward
            if collision or goal:
                break
        print(f"Episode {i+1}: reward={episode_reward:.2f}, collision={collision}, goal={goal}")
        total_reward += episode_reward
        total_collision += int(collision)
        total_goal += int(goal)

    print("\n========== Summary ==========")
    print(f"Average reward: {total_reward / nr_eval_episodes:.2f}")
    print(f"Goal reached: {total_goal / nr_eval_episodes * 100:.1f}%")
    print(f"Collision rate: {total_collision / nr_eval_episodes * 100:.1f}%")
    print("=============================\n")

if __name__ == "__main__":
    test_model(
        model_path_actor="/home/ljyyds/DRL-Robot-Navigation-ROS2/src/drl_navigation_ros2/models/SAC/SAC_actor.pth",
        model_path_critic="/home/ljyyds/DRL-Robot-Navigation-ROS2/src/drl_navigation_ros2/models/SAC/SAC_critic.pth",
        nr_eval_episodes=10,
        max_steps=300,
    )
