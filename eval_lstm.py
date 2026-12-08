import mujoco
import mujoco.viewer
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from quadruped_env_paper_2 import Quadruped_Env
import time
import numpy as np

env = DummyVecEnv([lambda: Quadruped_Env(render_mode='human',
                                         xml_path='mjcf/rough_scene.xml')])

env = VecNormalize.load('run_clear_slip.pkl', env)

env.training = False
env.norm_reward = False

command = np.array([0.5, 0.5, 0.0])
target_ang_velocity = np.array([0.0, 0.0, 0.3])

env.set_attr("enable_curriculum", False)
def set_cmd():
    env.set_attr("command", command)
    env.set_attr("target_ang_velocity", target_ang_velocity)

model = RecurrentPPO.load('run_clear_slip/best_model.zip', env=env, device="cpu")

obs = env.reset()
set_cmd()
lstm_states = None
episode_starts = np.ones((env.num_envs,), dtype=bool)

while True:
    action, lstm_states = model.predict(obs, state=lstm_states,
                                        episode_start=episode_starts,
                                        deterministic=True)
    obs, reward, done, info = env.step(action)
    episode_starts = done            # missing line: True only on the step after a reset
    if done[0]:
        set_cmd()                    # env already auto-reset; no env.reset() here

    env.render()
    time.sleep(0.03)



