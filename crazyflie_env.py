import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matlab.engine
import os

class CrazyflieOrbitEnv(gym.Env):
    def __init__(self, R_des=1.0, H_des=1.0, v_des=0.5, max_steps=400):
        super().__init__()
        
        self.R_des = float(R_des)       # Raio da órbita: 1.0 metro
        self.H_des = float(H_des)       # Altitude acima do alvo: 1.0 metro
        self.v_des = float(v_des)       # Velocidade tangencial: 0.5 m/s
        self.target_pos = [0.0, 0.0, 0.0]
        self.max_steps = max_steps
        self.current_step = 0
        
        # Limites realistas de velocidade para o Crazyflie (m/s e rad/s)
        max_v = 1.0
        max_w = 2.0
        act_high = np.array([max_v, max_v, max_v, max_w] * 2, dtype=np.float32)
        self.action_space = spaces.Box(low=-act_high, high=act_high, dtype=np.float32)
        
        # 18 variáveis de observação
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32)
        
        print("Initializing MATLAB engine in background...")
        self.eng = matlab.engine.start_matlab()
        # Garante que o MATLAB encontra o ficheiro step_env.m na pasta atual
        self.eng.addpath(os.path.abspath(os.path.dirname(__file__)), nargout=0)
        print("MATLAB ready!")
        
        self.state = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        
        # Inicializa os 2 drones em posições aleatórias perto da órbita
        ang1 = self.np_random.uniform(-np.pi, np.pi)
        ang2 = ang1 + np.pi + self.np_random.uniform(-0.8, 0.8) # Começa perto de 180º com ruído
        r1 = self.R_des + self.np_random.uniform(-0.3, 0.3)
        r2 = self.R_des + self.np_random.uniform(-0.3, 0.3)
        
        x1, y1, z1 = r1 * np.cos(ang1), r1 * np.sin(ang1), self.H_des + self.np_random.uniform(-0.2, 0.2)
        x2, y2, z2 = r2 * np.cos(ang2), r2 * np.sin(ang2), self.H_des + self.np_random.uniform(-0.2, 0.2)
        
        # Yaw inicial com algum erro
        psi1 = np.arctan2(-y1, -x1) + self.np_random.uniform(-0.5, 0.5)
        psi2 = np.arctan2(-y2, -x2) + self.np_random.uniform(-0.5, 0.5)
        
        self.state = [x1, y1, z1, 0.0, 0.0, 0.0, psi1,
                      x2, y2, z2, 0.0, 0.0, 0.0, psi2]
        
        # Dá um passo nulo para obter a observação inicial
        _, obs, _, _ = self._call_matlab([0.0]*8)
        return obs, {}

    def step(self, action):
        self.current_step += 1
        next_state, obs, reward, done = self._call_matlab(action.tolist())
        self.state = next_state
        
        truncated = self.current_step >= self.max_steps
        return obs, float(reward), bool(done), truncated, {}

    def _call_matlab(self, action_list):
        m_state = matlab.double(self.state)
        m_action = matlab.double(action_list)
        m_target = matlab.double(self.target_pos)
        
        next_state, obs, reward, done = self.eng.step_env(
            m_state, m_action, m_target, self.R_des, self.H_des, self.v_des, nargout=4
        )
        return list(next_state[0]), np.array(obs[0], dtype=np.float32), reward, done

    def close(self):
        if self.eng is not None:
            self.eng.quit()