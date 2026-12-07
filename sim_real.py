import glob
import os
import numpy as np
import matplotlib.pyplot as plt
import matlab.engine
from stable_baselines3 import PPO
from crazyflie_env import CrazyflieEpicicloEnv


def main():
    lista_modelos = glob.glob("models/*.zip")
    if not lista_modelos:
        raise FileNotFoundError("Nenhum modelo .zip encontrado na pasta 'models/'.")

    ultimo_modelo = max(lista_modelos, key=os.path.getctime)
    print(f"A iniciar visualização em tempo real com: {ultimo_modelo}")

    eng = matlab.engine.start_matlab()
    eng.addpath(os.path.abspath("."), nargout=0)

    env = CrazyflieEpicicloEnv(eng)
    model = PPO.load(ultimo_modelo, env=env)

    # Configurar janela interativa
    plt.ion()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.grid(True)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title("Simulação PPO em Tempo Real (Líder - Seguidor)")

    # Ponto Central C e Órbita de referência R1
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(0, 0, "ko", markersize=8, label="Centro C")
    ax.plot(1.20 * np.cos(theta), 1.20 * np.sin(theta), color="purple", linestyle="--", alpha=0.6, label="Órbita R1 (1.20 m)")

    # Elementos dinâmicos (órbita móvel R2, trajetórias, drones e câmaras)
    orbita_d2, = ax.plot([], [], color="green", linestyle="--", alpha=0.6, label="Órbita R2 (0.65 m)")
    traj1_line, = ax.plot([], [], "b:", linewidth=1.2)
    traj2_line, = ax.plot([], [], "r:", linewidth=1.2)
    drone1_pt, = ax.plot([], [], "ks", markersize=10, label="Drone 1 (Leader)")
    drone2_pt, = ax.plot([], [], "bs", markersize=9, label="Drone 2 (Follower)")

    cam1_quiver = ax.quiver([0], [0], [0], [0], angles="xy", scale_units="xy", scale=1, color="red", width=0.008)
    cam2_quiver = ax.quiver([0], [0], [0], [0], angles="xy", scale_units="xy", scale=1, color="darkorange", width=0.008)
    ax.legend(loc="upper right")

    obs, _ = env.reset(seed=42)
    hist_x1, hist_y1, hist_x2, hist_y2 = [], [], [], []

    for step in range(env.max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)

        s = env.state
        x1, y1, psi1 = s[0], s[1], s[6]
        x2, y2, psi2 = s[7], s[8], s[13]

        hist_x1.append(x1)
        hist_y1.append(y1)
        hist_x2.append(x2)
        hist_y2.append(y2)

        # Atualizar posições, órbitas e setas das câmaras
        drone1_pt.set_data([x1], [y1])
        drone2_pt.set_data([x2], [y2])
        traj1_line.set_data(hist_x1, hist_y1)
        traj2_line.set_data(hist_x2, hist_y2)
        orbita_d2.set_data(x1 + 0.65 * np.cos(theta), y1 + 0.65 * np.sin(theta))

        cam1_quiver.set_offsets([[x1, y1]])
        cam1_quiver.set_UVC([0.45 * np.cos(psi1)], [0.45 * np.sin(psi1)])

        cam2_quiver.set_offsets([[x2, y2]])
        cam2_quiver.set_UVC([0.40 * np.cos(psi2)], [0.40 * np.sin(psi2)])

        fig.canvas.draw()
        fig.canvas.flush_events()
        plt.pause(0.03)  # Controla a velocidade da animação (~tempo real)

        if terminated or truncated:
            print(f"Episódio terminado no passo {step + 1}.")
            break

    plt.ioff()
    plt.show()
    eng.quit()


if __name__ == "__main__":
    main()