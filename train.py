import os
from datetime import datetime
import matlab.engine
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from crazyflie_env import CrazyflieEpicicloEnv


def linear_schedule(initial_value: float):
    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return func


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("models/checkpoints", exist_ok=True)

    print("A iniciar motor MATLAB...")
    eng = matlab.engine.start_matlab()
    eng.addpath(os.path.abspath("."), nargout=0)

    env = Monitor(CrazyflieEpicicloEnv(eng))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    run_name = f"ppo_epiciclo_{timestamp}"

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path="./models/checkpoints/",
        name_prefix=run_name
    )

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=linear_schedule(3e-4),
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.002,
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=1
    )

    print(f"A iniciar treino PPO ({run_name})...")
    model.learn(total_timesteps=500_000, callback=checkpoint_callback)

    model_path = f"models/{run_name}"
    model.save(model_path)
    print(f"Treino concluído! Modelo guardado em: {model_path}.zip")

    eng.quit()


if __name__ == "__main__":
    main()