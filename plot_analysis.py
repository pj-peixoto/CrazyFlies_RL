import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from crazyflie_env import CrazyflieOrbitEnv

# 1. Carregar ambiente e modelo treinado
env = CrazyflieOrbitEnv(R_des=1.0, H_des=1.0, v_des=0.5, max_steps=400)
model = PPO.load("ppo_crazyflies_loiter")

obs, _ = env.reset()
historico_estados = []

# 2. Correr 1 episódio de teste (sem ações aleatórias)
for _ in range(400):
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, truncated, _ = env.step(action)
    historico_estados.append(env.state)
    if done or truncated:
        break

env.close()
estados = np.array(historico_estados)
tempo = np.arange(len(estados)) * 0.05  # Cada passo = 0.05s (20 Hz)

# Extrair posições e ângulos
x1, y1, z1, psi1 = estados[:, 0], estados[:, 1], estados[:, 2], estados[:, 6]
x2, y2, z2, psi2 = estados[:, 7], estados[:, 8], estados[:, 9], estados[:, 13]

# Calcular métricas de controlo
r1 = np.hypot(x1, y1)
r2 = np.hypot(x2, y2)

theta1 = np.arctan2(y1, x1)
theta2 = np.arctan2(y2, x2)
desfasamento_deg = np.abs(np.rad2deg(np.arctan2(np.sin(theta1 - theta2), np.cos(theta1 - theta2))))

erro_cam1 = np.rad2deg(np.arctan2(np.sin(np.arctan2(-y1, -x1) - psi1), np.cos(np.arctan2(-y1, -x1) - psi1)))
erro_cam2 = np.rad2deg(np.arctan2(np.sin(np.arctan2(-y2, -x2) - psi2), np.cos(np.arctan2(-y2, -x2) - psi2)))

# 3. Gerar os 4 Plots de Análise
fig = plt.figure(figsize=(14, 10))

# Plot 1: Trajetória 3D + Direção das Câmaras
ax1 = fig.add_subplot(2, 2, 1, projection='3d')
ax1.plot(x1, y1, z1, label='Drone 1', color='tab:blue', linewidth=2)
ax1.plot(x2, y2, z2, label='Drone 2', color='tab:orange', linewidth=2)
ax1.scatter([0], [0], [0], color='red', s=80, label='Alvo Central')

# Desenhar setas das câmaras a cada 25 passos
idx = np.arange(0, len(estados), 25)
ax1.quiver(x1[idx], y1[idx], z1[idx], np.cos(psi1[idx]), np.sin(psi1[idx]), np.zeros_like(idx),
           length=0.35, color='blue', alpha=0.6)
ax1.quiver(x2[idx], y2[idx], z2[idx], np.cos(psi2[idx]), np.sin(psi2[idx]), np.zeros_like(idx),
           length=0.35, color='orange', alpha=0.6)
ax1.set_title("Trajetória 3D e Orientação das Câmaras")
ax1.set_xlabel("X (m)"); ax1.set_ylabel("Y (m)"); ax1.set_zlabel("Z (m)")
ax1.legend()

# Plot 2: Desfasamento Angular entre os 2 Drones (Alvo: 180º)
ax2 = fig.add_subplot(2, 2, 2)
ax2.plot(tempo, desfasamento_deg, color='purple', linewidth=2, label='Desfasamento Real')
ax2.axhline(180, color='black', linestyle='--', label='Objetivo (180°)')
ax2.set_title("Desfasamento Angular entre Drones")
ax2.set_xlabel("Tempo (s)"); ax2.set_ylabel("Ângulo (graus)")
ax2.set_ylim([0, 200])
ax2.grid(True); ax2.legend()

# Plot 3: Erro de Apontamento da Câmara ao Centro (Alvo: 0º)
ax3 = fig.add_subplot(2, 2, 3)
ax3.plot(tempo, erro_cam1, label='Erro Câmara Drone 1', color='tab:blue')
ax3.plot(tempo, erro_cam2, label='Erro Câmara Drone 2', color='tab:orange')
ax3.axhline(0, color='black', linestyle='--')
ax3.set_title("Erro de Apontamento da Câmara ao Centro")
ax3.set_xlabel("Tempo (s)"); ax3.set_ylabel("Erro Yaw (graus)")
ax3.grid(True); ax3.legend()

# Plot 4: Estabilidade do Raio e Altitude (Alvo: 1.0m)
ax4 = fig.add_subplot(2, 2, 4)
ax4.plot(tempo, r1, label='Raio Drone 1', color='tab:blue')
ax4.plot(tempo, r2, label='Raio Drone 2', color='tab:orange')
ax4.plot(tempo, z1, '--', label='Altitude Drone 1', color='tab:cyan')
ax4.plot(tempo, z2, '--', label='Altitude Drone 2', color='tab:red')
ax4.axhline(1.0, color='black', linestyle=':', label='Referência (1.0 m)')
ax4.set_title("Raio da Órbita e Altitude")
ax4.set_xlabel("Tempo (s)"); ax4.set_ylabel("Metros (m)")
ax4.grid(True); ax4.legend()

plt.tight_layout()
plt.savefig("resultados_loiter.png", dpi=300)
plt.show()