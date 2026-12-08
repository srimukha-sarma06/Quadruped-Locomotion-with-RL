import mujoco
import mujoco.viewer
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from quadruped_env_paper_2 import Quadruped_Env
import time
import numpy as np

env = DummyVecEnv([lambda: Quadruped_Env(render_mode='human',
                                         xml_path='mjcf/flat_scene.xml')])

env = VecNormalize.load('run_4.pkl', env)

env.training = False
env.norm_reward = False

command = np.array([0.5, 0.5, 0.0])
target_ang_velocity = np.array([0.0, 0.0, 0.3])

env.set_attr("enable_curriculum", False)
def set_cmd():
    env.set_attr("command", command)
    env.set_attr("target_ang_velocity", target_ang_velocity)

model = PPO.load('checkpoints/run_4/run_4_10000000_steps.zip', env=env, device="cpu")

obs = env.reset()
set_cmd()

while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, info = env.step(action)
    if done:
        set_cmd()

    env.render()
    time.sleep(0.03) 

    if done:
        obs = env.reset()



