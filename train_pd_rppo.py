from sb3_contrib import RecurrentPPO
from quadruped_env_paper_2 import Quadruped_Env
from stable_baselines3.common.vec_env import VecNormalize, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
import torch.nn as nn
from stable_baselines3.common.callbacks import BaseCallback


class VelocityLogger(BaseCallback):
    def _on_step(self):
        vel = self.training_env.get_attr("last_forward_vel")
        self.logger.record("robot/forward_velocity", f"{vel[0]}x, {vel[1]}y, {vel[2]}z")
        return True
    
if __name__ == '__main__':

    num_envs = 8

    def make_env():
        def _init():
            env = Quadruped_Env(render_mode='human', xml_path="mjcf/flat_scene.xml", enable_curriculum=True)
            env.enable_curriculum = True
            env = Monitor(env)
            return env
        return _init

    env = SubprocVecEnv([make_env() for _ in range(num_envs)])

    env = VecNormalize.load(
        "run_4.pkl",
        env
    )
    env.training = True

    policy_kwargs = dict(
        activation_fn = nn.Tanh,
        net_arch = dict(pi=[512, 256, 128], vf=[512, 256, 128]),
        log_std_init = -2.0
    )

    checkpoint = CheckpointCallback(
        save_freq=10_000_000 // num_envs,
        save_path="./checkpoints/run_clear_slip",
        name_prefix="run_clear_slip",
        save_vecnormalize=True
    )

    eval_callback = EvalCallback(
        env,
        best_model_save_path="./run_clear_slip/",
        log_path="./logs/",
        eval_freq = 100000,
        deterministic=True,
        render=False
    )

    model = RecurrentPPO.load(
        "checkpoints/run_4/run_4_10000000_steps.zip",
        env,
        learning_rate=1e-5, 
        gamma=0.99,
        gae_lambda=0.95,        # Factor for trade-off of bia vs variance(increased from 0.95 for smoothness)
        clip_range=0.2,         
        ent_coef=0.001,         
        device="cpu",
        vf_coef=0.5,
        n_epochs=6,
        n_steps=4096,
        batch_size=2048,
        policy_kwargs=policy_kwargs,
        max_grad_norm = 0.5,
        verbose=1,
        tensorboard_log = './ppo_logs_3'
    )
    try:
        model.learn(
            total_timesteps=100_000_000,
            callback=[checkpoint, VelocityLogger(), eval_callback],
        )
    except Exception as e:
        print("Training error.", e)
        raise

    finally:
        model.save("run_clear_slip")
        env.save("run_clear_slip.pkl")

