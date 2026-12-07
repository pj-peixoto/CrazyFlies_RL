import glob
import os
import numpy as np
import matplotlib.pyplot as plt
import matlab.engine
from stable_baselines3 import PPO
from crazyflie_env import CrazyflieEpicicloEnv


def wrap_to_pi(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def main():
    lista_modelos = glob.glob("models/*.zip")
    if not lista_modelos:
        raise FileNotFoundError("Nenhum modelo .zip encontrado na pasta 'models/'.")

    ultimo_modelo = max(lista_modelos, key=os.path.getctime)
    print(f"A carregar modelo: {ultimo_modelo}")

    eng = matlab.engine.start_matlab()
    eng.addpath(os.path.abspath("."), nargout=0)

    env = CrazyflieEpicicloEnv(eng)
    model = PPO.load(ultimo_modelo, env=env)

    obs, _ = env.reset(seed=42)
    traj_p1, traj_p2 = [], []
    psi1_hist, psi2_hist = [], []
    r1_hist, r2_hist = [], []
    z1_hist, z2_hist = [], []
    err_cam1_hist, err_cam2_hist = [], []

    for _ in range(env.max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)

        s = env.state
        p1, psi1 = s[0:3], s[6]
        p2, psi2 = s[7:10], s[13]
        dp = p2 - p1

        r1 = np.hypot(p1[0], p1[1])
        r2 = np.hypot(dp[0], dp[1])

        psi1_des = np.arctan2(-p1[1], -p1[0])
        psi2_des = np.arctan2(-dp[1], -dp[0])

        err_cam1 = np.degrees(wrap_to_pi(psi1_des - psi1))
        err_cam2 = np.degrees(wrap_to_pi(psi2_des - psi2))

        traj_p1.append(p1.copy())
        traj_p2.append(p2.copy())
        psi1_hist.append(psi1)
        psi2_hist.append(psi2)
        r1_hist.append(r1)
        r2_hist.append(r2)
        z1_hist.append(p1[2])
        z2_hist.append(p2[2])
        err_cam1_hist.append(err_cam1)
        err_cam2_hist.append(err_cam2)

        if terminated or truncated:
            break

    eng.quit()

    traj_p1 = np.array(traj_p1)
    traj_p2 = np.array(traj_p2)
    tempo = np.arange(len(r1_hist)) * 0.05

    fig = plt.figure(figsize=(14, 9))

    # 1. Trajetória 3D e Orientação das Câmaras
    ax1 = fig.add_subplot(2, 2, 1, projection="3d")
    ax1.plot(traj_p1[:, 0], traj_p1[:, 1], traj_p1[:, 2], "k-", lw=2, label="Drone 1 (Leader)")
    ax1.plot(traj_p2[:, 0], traj_p2[:, 1], traj_p2[:, 2], color="tab:blue", lw=1.5, label="Drone 2 (Follower)")
    ax1.scatter([0], [0], [1.0], color="red", s=70, label="Central Point")
    ax1.scatter(traj_p1[0, 0], traj_p1[0, 1], traj_p1[0, 2], color="black", marker="o", s=35)
    ax1.scatter(traj_p2[0, 0], traj_p2[0, 1], traj_p2[0, 2], color="tab:blue", marker="o", s=35)

    step_q = max(1, len(traj_p1) // 15)
    ax1.quiver(
        traj_p1[::step_q, 0], traj_p1[::step_q, 1], traj_p1[::step_q, 2],
        np.cos(psi1_hist[::step_q]), np.sin(psi1_hist[::step_q]), np.zeros_like(psi1_hist[::step_q]),
        color="red", length=0.3, normalize=True
    )
    ax1.quiver(
        traj_p2[::step_q, 0], traj_p2[::step_q, 1], traj_p2[::step_q, 2],
        np.cos(psi2_hist[::step_q]), np.sin(psi2_hist[::step_q]), np.zeros_like(psi2_hist[::step_q]),
        color="darkorange", length=0.25, normalize=True
    )

    ax1.set_xlim([-2.2, 2.2])
    ax1.set_ylim([-2.2, 2.2])
    ax1.set_zlim([0.0, 2.0])
    ax1.set_box_aspect([1, 1, 0.5])
    ax1.set_title("Trajetória 3D (Epiciclo) e Câmaras")
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend()

    # 2. Raios das Órbitas R1 e R2
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.plot(tempo, r1_hist, "k-", label="Raio R1 (Drone 1 -> Centro)")
    ax2.axhline(1.20, color="k", linestyle="--", alpha=0.6, label="Ref R1 (1.20 m)")
    ax2.plot(tempo, r2_hist, color="tab:blue", label="Raio R2 (Drone 2 -> Drone 1)")
    ax2.axhline(0.65, color="tab:blue", linestyle="--", alpha=0.6, label="Ref R2 (0.65 m)")
    ax2.set_title("Estabilidade dos Raios Orbitais (R1 e R2)")
    ax2.set_xlabel("Tempo (s)")
    ax2.set_ylabel("Raio (m)")
    ax2.grid(True)
    ax2.legend()

    # 3. Erro de Apontamento das Câmaras
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(tempo, err_cam1_hist, "k-", label="Erro Câmara Drone 1 -> Centro")
    ax3.plot(tempo, err_cam2_hist, color="tab:blue", label="Erro Câmara Drone 2 -> Drone 1")
    ax3.axhline(0.0, color="red", linestyle="--")
    ax3.set_title("Erro de Apontamento das Câmaras (Yaw)")
    ax3.set_xlabel("Tempo (s)")
    ax3.set_ylabel("Erro Yaw (graus)")
    ax3.grid(True)
    ax3.legend()

    # 4. Altitude e Distância de Segurança
    ax4 = fig.add_subplot(2, 2, 4)
    dist_3d = np.linalg.norm(traj_p2 - traj_p1, axis=1)
    ax4.plot(tempo, z1_hist, "k--", label="Altitude Drone 1")
    ax4.plot(tempo, z2_hist, color="tab:blue", linestyle="--", label="Altitude Drone 2")
    ax4.plot(tempo, dist_3d, color="tab:green", lw=2, label="Distância 3D entre Drones")
    ax4.axhline(0.25, color="red", linestyle=":", label="Limite Colisão (0.25 m)")
    ax4.set_title("Altitude e Separação de Segurança")
    ax4.set_xlabel("Tempo (s)")
    ax4.set_ylabel("Metros (m)")
    ax4.grid(True)
    ax4.legend()

    plt.tight_layout()
    plt.savefig("resultado_ppo_epiciclo.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()