import gymnasium as gym
import matlab
import numpy as np
from gymnasium import spaces


class CrazyflieEpicicloEnv(gym.Env):
    def __init__(self, eng):
        super().__init__()
        self.eng = eng
        self.max_steps = 400
        self.current_step = 0

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(20,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        R1, R2, H = 1.20, 0.65, 1.00
        v1_des, v2_orb = 0.50, 0.40

        theta1 = self.np_random.uniform(-np.pi, np.pi)
        theta2 = self.np_random.uniform(-np.pi, np.pi)

        x1, y1 = R1 * np.cos(theta1), R1 * np.sin(theta1)
        vx1, vy1 = -v1_des * np.sin(theta1), v1_des * np.cos(theta1)

        x2, y2 = x1 + R2 * np.cos(theta2), y1 + R2 * np.sin(theta2)
        vx2, vy2 = vx1 - v2_orb * np.sin(theta2), vy1 + v2_orb * np.cos(theta2)

        psi1 = np.arctan2(-y1, -x1)
        psi2 = np.arctan2(y1 - y2, x1 - x2)

        self.state = np.array([
            x1, y1, H, vx1, vy1, 0.0, psi1,
            x2, y2, H, vx2, vy2, 0.0, psi2
        ], dtype=np.float64)

        # Inicializa a ação mantendo a velocidade tangencial atual no primeiro instante
        init_action = np.array([vx1, vy1, 0.0, 0.0, vx2, vy2, 0.0, 0.0], dtype=np.float64)
        next_state, obs, _, _ = self.eng.step_env(
            matlab.double(self.state.reshape(-1, 1).tolist()),
            matlab.double(init_action.reshape(-1, 1).tolist()),
            0.0,
            nargout=4
        )
        self.state = np.array(next_state, dtype=np.float64).flatten()
        return np.array(obs, dtype=np.float32).flatten(), {}

    def step(self, action):
        self.current_step += 1

        scaled_action = np.array([
            action[0] * 1.2, action[1] * 1.2, action[2] * 0.6, action[3] * 2.5,
            action[4] * 1.5, action[5] * 1.5, action[6] * 0.6, action[7] * 3.0
        ], dtype=np.float64)

        next_state, obs, reward, done = self.eng.step_env(
            matlab.double(self.state.reshape(-1, 1).tolist()),
            matlab.double(scaled_action.reshape(-1, 1).tolist()),
            0.0,
            nargout=4
        )
        self.state = np.array(next_state, dtype=np.float64).flatten()
        terminated = bool(done)
        truncated = self.current_step >= self.max_steps

        return np.array(obs, dtype=np.float32).flatten(), float(reward), terminated, truncated, {}