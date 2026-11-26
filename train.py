from stable_baselines3 import PPO
from crazyflie_env import CrazyflieOrbitEnv

if __name__ == "__main__":
    env = CrazyflieOrbitEnv(R_des=1.0, H_des=1.0, v_des=0.5)
    
    # Cria o agente PPO
    model = PPO("MlpPolicy", env, verbose=1, learning_rate=3e-4, batch_size=64)
    
    print("Initializing Reinforcement Learning Training...")
    model.learn(total_timesteps=150_000)
    
    model.save("ppo_crazyflies_loiter")
    print("Model saved successfully!")
    env.close()