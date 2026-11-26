function [next_state, obs, reward, done] = step_env(state, action, target_pos, R_des, H_des, v_des)
    % state: [x1, y1, z1, vx1, vy1, vz1, psi1,  x2, y2, z2, vx2, vy2, vz2, psi2] (14 elementos)
    % action: [vx1_cmd, vy1_cmd, vz1_cmd, wz1_cmd,  vx2_cmd, vy2_cmd, vz2_cmd, wz2_cmd] (8 elementos)
    % target_pos: [xc, yc, zc]
    
    state = double(state(:))';
    action = double(action(:))';
    target_pos = double(target_pos(:))';
    
    % Parâmetros de simulação (20 Hz de decisão RL com 10 sub-passos de 0.005s)
    dt = 0.005;
    sub_steps = 10;
    tau_v = 0.15; % Constante de tempo do controlador de velocidade do Crazyflie
    
    s = state;
    for k = 1:sub_steps
        % Drone 1
        s(4:6) = s(4:6) + (dt / tau_v) * (action(1:3) - s(4:6)); % Velocidades reais
        s(1:3) = s(1:3) + s(4:6) * dt;                           % Posição
        s(7)   = wrapToPi(s(7) + action(4) * dt);                % Yaw
        
        % Drone 2
        s(11:13) = s(11:13) + (dt / tau_v) * (action(5:7) - s(11:13));
        s(8:10)  = s(8:10) + s(11:13) * dt;
        s(14)    = wrapToPi(s(14) + action(8) * dt);
    end
    next_state = s;
    
    % Extrair variáveis relativas ao ponto central
    xc = target_pos(1); yc = target_pos(2); zc = target_pos(3);
    
    dx1 = s(1) - xc; dy1 = s(2) - yc; dz1 = s(3) - zc;
    dx2 = s(8) - xc; dy2 = s(9) - yc; dz2 = s(10) - zc;
    
    r1 = hypot(dx1, dy1) + 1e-6;
    r2 = hypot(dx2, dy2) + 1e-6;
    
    % Ângulos polares em torno do centro
    theta1 = atan2(dy1, dx1);
    theta2 = atan2(dy2, dx2);
    
    % Yaw desejado para cada câmara apontar diretamente para o centro
    psi1_des = atan2(-dy1, -dx1);
    psi2_des = atan2(-dy2, -dx2);
    err_psi1 = wrapToPi(psi1_des - s(7));
    err_psi2 = wrapToPi(psi2_des - s(14));
    
    % Velocidade tangencial (sentido anti-horário positivo)
    v_tang1 = (-dy1 * s(4) + dx1 * s(5)) / r1;
    v_tang2 = (-dy2 * s(11) + dx2 * s(12)) / r2;
    
    % --- FUNÇÃO DE RECOMPENSA COOPERATIVA ---
    % 1. Manter raio R_des e altitude H_des
    r_orbita = -1.5 * (abs(r1 - R_des) + abs(r2 - R_des)) ...
               -2.0 * (abs(dz1 - H_des) + abs(dz2 - H_des));
           
    % 2. Manter velocidade de loiter circular
    r_vel = -1.0 * (abs(v_tang1 - v_des) + abs(v_tang2 - v_des));
    
    % 3. Apontar ambas as câmaras para o centro (máximo +2.0)
    r_cam = 1.0 * (cos(err_psi1) + cos(err_psi2));
    
    % 4. Desfasamento angular de 180 graus (pi radianos -> máximo +2.0)
    phase_diff = wrapToPi(theta1 - theta2);
    r_fase = 2.0 * (1 - cos(phase_diff)) / 2;
    
    % Distância entre os dois drones
    dist_drones = norm(s(1:3) - s(8:10));
    
    % Condições de paragem (colisão, chão ou sair muito longe)
    done = false;
    r_seg = 0.5; % Bónus de sobrevivência
    if dist_drones < 0.35 || s(3) < 0.1 || s(10) < 0.1 || r1 > 4.0 || r2 > 4.0
        done = true;
        r_seg = -50.0;
    end
    
    reward = r_orbita + r_vel + r_cam + r_fase + r_seg;
    
    % --- VETOR DE OBSERVAÇÃO (18 variáveis normalizadas) ---
    obs = [ ...
        dx1/2, dy1/2, (dz1 - H_des), (r1 - R_des), sin(err_psi1), cos(err_psi1), v_tang1, ...
        dx2/2, dy2/2, (dz2 - H_des), (r2 - R_des), sin(err_psi2), cos(err_psi2), v_tang2, ...
        sin(phase_diff), cos(phase_diff), (s(1)-s(8))/2, (s(2)-s(9))/2 ...
    ];
end