import json
import os
import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from environment import ManExMaEnv

def mask_fn(env):
    return env.valid_action_mask()

# Learning rate scheduler
def linear_schedule(initial_value):
    def func(progress_remaining):
        return progress_remaining * initial_value
    return func

if __name__ == "__main__":
    # 1. Initialize Environment
    env = ManExMaEnv()
    env = ActionMasker(env, mask_fn)
    
    # # 2. Create PPO Agent
    # model = MaskablePPO(
    #     "MlpPolicy",
    #     env,
    #     verbose=1,
    #     gamma=1, 
    #     learning_rate=0.0001,
    #     clip_range=0.2,
    #     ent_coef=0.01, 
    #     n_steps=4096,
    #     batch_size=256,
    #     vf_coef=1.0
    # )
    # model = MaskablePPO.load("ppo_manexma_v8", env=env)
    # model.n_steps    = 2048  # 2048 / 128 = 16 batches -- valid
    # model.batch_size = 128
    model = MaskablePPO.load(
        "ppo_manexma_v8.zip",
        env=env,
        custom_objects={
            "clip_range":  0.1,    # confirmed working -- keep
            "n_steps":    4096,
            "batch_size":  128,
            "n_epochs":    10,
            "vf_coef":     1.0,    # back from 2.0 -- 2.0 causes spikes
            "ent_coef":    0.01,
        }
    )
    
    # 3. Train
    print("Starting Long-Term Profitability Training...")
    try:
        # model.learn(total_timesteps=1500000)
        model.learn(total_timesteps=20000000, reset_num_timesteps=False)
    except KeyboardInterrupt:
        print("Training interrupted manually.")

    model.save("ppo_manexma_v8")
    print("Model saved!")
