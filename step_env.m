function [next_state, obs, reward, done] = step_env(state, action, ~)
    % state:  [x1, y1, z1, vx1, vy1, vz1, psi1,  x2, y2, z2, vx2, vy2, vz2, psi2] (14x1)
    % action: [vx1_cmd, vy1_cmd, vz1_cmd, dpsi1_cmd,  vx2_cmd, vy2_cmd, vz2_cmd, dpsi2_cmd] (8x1)

    dt = 0.005;
    n_substeps = 10; % Passo RL = 0.05 s (20 Hz)
    tau_v = 0.15;

    R1_des = 1.20;   % Raio órbita principal (Drone 1 -> Central Point)
    R2_des = 0.65;   % Raio órbita satélite (Drone 2 -> Drone 1)
    H_des  = 1.00;   % Altitude desejada (m)
    v1_des = 0.50;   % Velocidade tangencial Drone 1 (m/s)
    v2_orb = 0.40;   % Velocidade tangencial relativa do Drone 2 em torno do Drone 1 (m/s)

    % Extrair estados atuais
    p1 = state(1:3);   v1 = state(4:6);   psi1 = state(7);
    p2 = state(8:10);  v2 = state(11:13); psi2 = state(14);

    % 1. Integração física (resposta de 1ª ordem + cinemática)
    for k = 1:n_substeps
        v1 = v1 + (dt / tau_v) * (action(1:3) - v1);
        p1 = p1 + dt * v1;
        psi1 = wrapToPi(psi1 + dt * action(4));

        v2 = v2 + (dt / tau_v) * (action(5:7) - v2);
        p2 = p2 + dt * v2;
        psi2 = wrapToPi(psi2 + dt * action(8));
    end

    % 2. Métricas Drone 1 (relativas ao Central Point [0, 0, H_des])
    r1 = hypot(p1(1), p1(2)) + 1e-6;
    err_r1 = abs(r1 - R1_des);
    err_z1 = abs(p1(3) - H_des);

    t1_hat = [-p1(2)/r1; p1(1)/r1];
    r1_hat = [p1(1)/r1; p1(2)/r1];
    vt1 = dot(v1(1:2), t1_hat);
    vr1 = dot(v1(1:2), r1_hat);

    psi1_des = atan2(-p1(2), -p1(1));
    err_psi1 = abs(wrapToPi(psi1_des - psi1));

    % 3. Métricas Drone 2 (relativas ao Drone 1)
    dp = p2 - p1;
    dv = v2 - v1;
    r2 = hypot(dp(1), dp(2)) + 1e-6;
    err_r2 = abs(r2 - R2_des);
    err_z2 = abs(dp(3));

    t2_hat = [-dp(2)/r2; dp(1)/r2];
    r2_hat = [dp(1)/r2; dp(2)/r2];
    vt2_rel = dot(dv(1:2), t2_hat);
    vr2_rel = dot(dv(1:2), r2_hat);

    psi2_des = atan2(-dp(2), -dp(1));
    err_psi2 = abs(wrapToPi(psi2_des - psi2));

    % 4. Função de Recompensa (com amortecimento radial + yaw preciso)
    rew_d1 = -2.5 * err_r1 - 1.5 * err_z1 - 1.0 * abs(vt1 - v1_des) ...
             - 1.8 * err_psi1 - 0.4 * abs(vr1);

    rew_d2 = -3.0 * err_r2 - 1.5 * err_z2 - 1.2 * abs(vt2_rel - v2_orb) ...
             - 2.0 * err_psi2 - 0.5 * abs(vr2_rel);

    rew_smooth = -0.02 * norm(action)^2;
    reward = rew_d1 + rew_d2 + rew_smooth;

    % 5. Repulsão suave e condições de paragem (colisão ou saída de arena)
    dist_3d = norm(dp);
    done = false;

    if dist_3d < 0.40
        reward = reward - 5.0 * (0.40 - dist_3d);
    end

    if dist_3d < 0.25 || p1(3) < 0.1 || p2(3) < 0.1 || r1 > 3.5 || r2 > 2.5
        reward = reward - 15.0;
        done = true;
    end

    % 6. Estado atualizado e vetor de observações relativas (20 variáveis)
    next_state = [p1; v1; psi1; p2; v2; psi2];
    obs = [
        p1; v1; r1 - R1_des; sin(psi1_des - psi1); cos(psi1_des - psi1); vt1; ...
        dp; dv; r2 - R2_des; sin(psi2_des - psi2); cos(psi2_des - psi2); vt2_rel
    ];
end