%% ============================================================
%  KalmanNet
%% ============================================================

clear; clc; close all;

%% ============================================================
%  SECTION 0 : Paramètres
%% ============================================================
C      = 3e8;
N      = 500;
Ts     = 1;
sigmab = 2;
sigmav = 1e-12;

P1 = [-1500; 1500];
P2 = [10000; 3000];
P3 = [1500; -1000];
Anchor_position = [P1, P2, P3];
Ns = 3;

A = [1 0 Ts 0; 0 1 0 Ts; 0 0 1 0; 0 0 0 1];
B = [(Ts^2)/2 0; 0 (Ts^2)/2; Ts 0; 0 Ts];
Q = sigmab * (B * B');

Zinit      = [1000; 1000; 0; 0];
z_est_init = Zinit;
P_est_init = 0.01 * eye(4);

dim_input  = Ns + 4 + 2;   % 9
dim_output = 4 * Ns;        % 12 — gain K vectorisé

R_approx = sigmav * eye(Ns);

%% ============================================================
%  SECTION 1 : Génération des données
%% ============================================================

N_train = 300;
sigmav_train_list = [1e-16, 1e-14, 1e-12, 1e-10, 1e-8];

train_Zmat   = cell(N_train, 1);
train_Ynois  = cell(N_train, 1);
train_sigmav = zeros(N_train, 1);

for k = 1:N_train
    idx_sv = randi(length(sigmav_train_list));
    sv_k   = sigmav_train_list(idx_sv);
    train_sigmav(k) = sv_k;

    [Zm, Yf] = generate_traj(Zinit, sigmab, Ts, N, k, Anchor_position);
    train_Zmat{k}  = Zm;
    train_Ynois{k} = Yf + sqrt(sv_k) * randn(Ns, N);
end

%% ============================================================
%  SECTION 2 : Construction des séquences
%% ============================================================

XTrain = cell(N_train, 1);
YTrain = cell(N_train, 1);

for k = 1:N_train
    Zmat   = train_Zmat{k};
    Ynoisy = train_Ynois{k};
    sv_k   = train_sigmav(k);

    z_est = z_est_init;
    P_est = P_est_init;

    seq_X = zeros(dim_input,  N);
    seq_Y = zeros(dim_output, N);

    for n = 1:N
        z_pred = A * z_est;
        P_pred = A * P_est * A' + Q;

        H_n    = compute_H(z_pred, Anchor_position, C, Ns);
        y_pred = compute_toa(z_pred, Anchor_position, C, Ns);

        delta_y = Ynoisy(:,n) - y_pred;
        delta_z = z_pred - z_est;

        norm_dy = norm(delta_y);
        norm_dz = norm(delta_z);

        if norm_dy > 1e-20; delta_y_n = delta_y / norm_dy;
        else;               delta_y_n = delta_y; end
        if norm_dz > 1e-10; delta_z_n = delta_z / norm_dz;
        else;               delta_z_n = delta_z; end

        seq_X(:,n) = [delta_y_n; delta_z_n;
                      log10(norm_dy + 1e-30);
                      log10(norm_dz + 1e-10)];

        % Cible : gain de Kalman analytique normalisé
        R_mat = sv_k * eye(Ns);
        S_n   = H_n * P_pred * H_n' + R_mat;
        K_n   = P_pred * H_n' / S_n;   % 4x3

        K_vec  = K_n(:);               % 12x1
        K_norm = norm(K_vec);
        if K_norm > 1e-20
            seq_Y(:,n) = K_vec / K_norm;
        else
            seq_Y(:,n) = K_vec;
        end

        % Mise à jour EKF pour itération suivante
        z_est = z_pred + K_n * delta_y;
        P_est = (eye(4) - K_n * H_n) * P_pred;
    end

    XTrain{k} = seq_X;
    YTrain{k} = seq_Y;
end

%% ============================================================
%  SECTION 3 : Architecture GRU
%% ============================================================

layers = [
    sequenceInputLayer(dim_input, 'Normalization','zscore')
    gruLayer(64, 'OutputMode','sequence')
    dropoutLayer(0.2)
    gruLayer(32, 'OutputMode','sequence')
    fullyConnectedLayer(dim_output)
    tanhLayer
    regressionLayer
];

idx_val = (N_train-29):N_train;   % 30 trajectoires de validation

options = trainingOptions('adam', ...
    'MaxEpochs', 300, ...
    'MiniBatchSize', 32, ...
    'InitialLearnRate', 1e-3, ...
    'LearnRateSchedule', 'piecewise', ...
    'LearnRateDropFactor', 0.3, ...
    'LearnRateDropPeriod', 100, ...
    'GradientThreshold', 1.0, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {XTrain(idx_val), YTrain(idx_val)}, ...
    'ValidationFrequency', 10, ...
    'ValidationPatience', 30, ...
    'Plots', 'training-progress');

net = trainNetwork(XTrain(1:N_train-30), YTrain(1:N_train-30), layers, options);

%% ============================================================
%  SECTION 5 : Évaluation nominale
%% ============================================================

N_test = 10;

test_Zmat  = cell(N_test, 1);
test_Ynois = cell(N_test, 1);

for k = 1:N_test
    [Zm, Yf] = generate_traj(Zinit, sigmab, Ts, N, 1000+k, Anchor_position);
    test_Zmat{k}  = Zm;
    test_Ynois{k} = Yf + sqrt(sigmav) * randn(Ns, N);
end

EQM_ekf_mat   = zeros(N_test, N);
EQM_knet_mat  = zeros(N_test, N);
DtoP_ekf_mat  = zeros(N_test, N);
DtoP_knet_mat = zeros(N_test, N);

for k = 1:N_test
    Zmat_k   = test_Zmat{k};
    Ynoisy_k = test_Ynois{k};

    [~, EQM_e, DtoP_e, ~] = EKF_track_traj(...
        Zmat_k, Ynoisy_k, z_est_init, P_est_init, ...
        sigmab, sigmav, Ts, N);

    net_k = resetState(net);

    [~, EQM_k, DtoP_k] = kalmannet_infer(...
        Zmat_k, Ynoisy_k, z_est_init, net_k, ...
        sigmab, Ts, N, Anchor_position, C, Q, A, Ns);

    EQM_ekf_mat(k,:)   = EQM_e;
    EQM_knet_mat(k,:)  = EQM_k;
    DtoP_ekf_mat(k,:)  = DtoP_e;
    DtoP_knet_mat(k,:) = DtoP_k;
end

% Moyennes Monte-Carlo
EQM_ekf_moy   = mean(EQM_ekf_mat,  1);
EQM_knet_moy  = mean(EQM_knet_mat, 1);
DtoP_ekf_moy  = mean(DtoP_ekf_mat, 1);
DtoP_knet_moy = mean(DtoP_knet_mat, 1);

%% ============================================================
%  SECTION 6 : Étude de robustesse
%% ============================================================

fprintf('\n=== Étude de robustesse ===\n');
fprintf('Observations générées avec σv²=1e-14 (vraie)\n');
fprintf('EKF paramétré avec de mauvaises valeurs de σv²\n\n');

sigmav_vraie  = 1e-14;
sigmav_errone = [1e-12, 1e-10, 1e-8, 1e-6];
Nw_rob        = 20;
nc            = 100;

EQM_rob_ekf   = zeros(length(sigmav_errone), 1);
DtoP_rob_ekf  = zeros(length(sigmav_errone), 1);
EQM_rob_knet  = zeros(length(sigmav_errone), 1);
DtoP_rob_knet = zeros(length(sigmav_errone), 1);

for i = 1:length(sigmav_errone)
    sv_faux = sigmav_errone(i);

    EQM_e_mat  = zeros(Nw_rob, N);
    EQM_k_mat  = zeros(Nw_rob, N);
    DtoP_e_mat = zeros(Nw_rob, N);
    DtoP_k_mat = zeros(Nw_rob, N);

    for nw = 1:Nw_rob
        [Zm, Yf] = generate_traj(Zinit, sigmab, Ts, N, ...
                                 200 + nw, Anchor_position);
        Yn = Yf + sqrt(sigmav_vraie) * randn(Ns, N);

        [~, EQM_e, DtoP_e, ~] = EKF_track_traj(...
            Zm, Yn, z_est_init, P_est_init, ...
            sigmab, sv_faux, Ts, N);

        net_nw = resetState(net);
        [~, EQM_k, DtoP_k] = kalmannet_infer(...
            Zm, Yn, z_est_init, net_nw, ...
            sigmab, Ts, N, Anchor_position, C, Q, A, Ns);

        EQM_e_mat(nw,:)  = EQM_e;
        EQM_k_mat(nw,:)  = EQM_k;
        DtoP_e_mat(nw,:) = DtoP_e;
        DtoP_k_mat(nw,:) = DtoP_k;
    end

    EQM_e_moy  = mean(EQM_e_mat,  1);
    EQM_k_moy  = mean(EQM_k_mat,  1);
    DtoP_e_moy = mean(DtoP_e_mat, 1);
    DtoP_k_moy = mean(DtoP_k_mat, 1);

    EQM_rob_ekf(i)   = mean(EQM_e_moy(nc:end));
    EQM_rob_knet(i)  = mean(EQM_k_moy(nc:end));
    DtoP_rob_ekf(i)  = mean(DtoP_e_moy(nc:end));
    DtoP_rob_knet(i) = mean(DtoP_k_moy(nc:end));

    fprintf('  σv²_EKF = %.0e : EQM_EKF=%.1f | EQM_KNet=%.1f\n', ...
            sv_faux, EQM_rob_ekf(i), EQM_rob_knet(i));
end

%% ============================================================
%  SECTION 7 : Visualisation
%% ============================================================

% --- Figure 1 : EQM nominale ---
figure('Name','Comparaison EQM nominale');
semilogy(EQM_ekf_moy,  'r-',  'LineWidth', 2); hold on;
semilogy(EQM_knet_moy, 'b--', 'LineWidth', 2);
xlabel('Itérations n');
ylabel('EQM (échelle log)');
title({'Comparaison EQM moyenne (N_{test}=10)'; ...
       'EKF classique vs KalmanNet — σ²v connue'});
legend('EKF classique', 'KalmanNet');
grid on;

% --- Figure 2 : DtoP nominale ---
figure('Name','Comparaison DtoP nominale');
plot(DtoP_ekf_moy,  'r-',  'LineWidth', 2); hold on;
plot(DtoP_knet_moy, 'b--', 'LineWidth', 2);
xlabel('Itérations n');
ylabel('Distance à la vraie position (m)');
title({'Comparaison DtoP moyenne'; ...
       'EKF classique vs KalmanNet — σ²v connue'});
legend('EKF classique', 'KalmanNet');
grid on;

% --- Figure 3 : Robustesse EQM ---
figure('Name','Robustesse EQM');
loglog(sigmav_errone, EQM_rob_ekf,  'r-o', 'LineWidth', 2); hold on;
loglog(sigmav_errone, EQM_rob_knet, 'b-s', 'LineWidth', 2);
nc_ref      = 100;
EQM_ekf_ref = mean(EQM_ekf_moy(nc_ref:end));
yline(EQM_ekf_ref, 'r:', 'EKF optimal (σv connue)', 'LineWidth', 1.5);
xlabel('σ²_v utilisée par l''EKF (fausse)');
ylabel('EQM finale');
title({'Robustesse au mauvais paramétrage de σ²v'; ...
       'Observations générées avec σ²v_{vraie} = 10^{-14}'});
legend('EKF (σv fausse)', 'KalmanNet (sans σv)', ...
       'EKF optimal (référence)');
grid on;

% --- Figure 4 : Robustesse DtoP ---
figure('Name','Robustesse DtoP');
loglog(sigmav_errone, DtoP_rob_ekf,  'r-o', 'LineWidth', 2); hold on;
loglog(sigmav_errone, DtoP_rob_knet, 'b-s', 'LineWidth', 2);
DtoP_ekf_ref = mean(DtoP_ekf_moy(nc_ref:end));
yline(DtoP_ekf_ref, 'r:', 'EKF optimal (σv connue)', 'LineWidth', 1.5);
xlabel('σ²_v utilisée par l''EKF (fausse)');
ylabel('DtoP finale (m)');
title('Robustesse DtoP : EKF vs KalmanNet');
legend('EKF (σv fausse)', 'KalmanNet (sans σv)');
grid on;

% --- Tableau récapitulatif ---
fprintf('\n=== TABLEAU FINAL DES PERFORMANCES ===\n\n');

nc_f = 100;
T_nominal = table(...
    {'EKF classique'; 'KalmanNet'}, ...
    [mean(EQM_ekf_moy(nc_f:end));  mean(EQM_knet_moy(nc_f:end))], ...
    [mean(DtoP_ekf_moy(nc_f:end)); mean(DtoP_knet_moy(nc_f:end))], ...
    'VariableNames', {'Méthode', 'EQM_final', 'DtoP_final_m'});
fprintf('--- Cas nominal (σv connue = 1e-12) ---\n');
disp(T_nominal);

T_rob = table(...
    sigmav_errone', ...
    EQM_rob_ekf,  EQM_rob_knet, ...
    DtoP_rob_ekf, DtoP_rob_knet, ...
    'VariableNames', {'sigmav_EKF_fausse', ...
                      'EQM_EKF', 'EQM_KNet', ...
                      'DtoP_EKF', 'DtoP_KNet'});
fprintf('\n--- Robustesse (σv vraie = 1e-14) ---\n');
disp(T_rob);

%% ============================================================
%  FONCTIONS LOCALES
%% ============================================================

% --- generate_traj ---
function [Zmat, Yf] = generate_traj(Zinit, sigmab, Ts, N, S_seed, Anchor_position)
    C = 3e8;
    A = [1 0 Ts 0; 0 1 0 Ts; 0 0 1 0; 0 0 0 1];
    B = [(Ts^2)/2 0; 0 (Ts^2)/2; Ts 0; 0 Ts];
    z = Zinit;
    randn('seed', S_seed);
    Zmat = zeros(4, N);
    for i = 1:N
        z = A * z + B * sqrt(sigmab) * randn(2,1);
        Zmat(:,i) = z;
    end
    Yf = zeros(size(Anchor_position, 2), N);
    for i = 1:N
        for j = 1:size(Anchor_position, 2)
            Yf(j,i) = (1/C) * norm(Zmat(1:2,i) - Anchor_position(:,j));
        end
    end
end

% --- compute_H ---
function H = compute_H(z_pred, Anchor_position, C, Ns)
    H = zeros(Ns, 4);
    for j = 1:Ns
        d = z_pred(1:2) - Anchor_position(:,j);
        r = norm(d);
        if r < 1e-6; r = 1e-6; end
        H(j,:) = (1/C) * [d'/r, 0, 0];
    end
end

% --- compute_toa ---
function y = compute_toa(z_pred, Anchor_position, C, Ns)
    y = zeros(Ns, 1);
    for j = 1:Ns
        y(j) = (1/C) * norm(z_pred(1:2) - Anchor_position(:,j));
    end
end

% --- EKF_track_traj ---
function [Zmat_est, EQM, DtoP, norm_P_est] = EKF_track_traj(...
    Zmat, Ynoisy, z_est, P_est, sigmau, sigmav, Ts, N)

    P1 = [-1500; 1500];
    P2 = [10000; 3000];
    P3 = [1500; -1000];
    Anchors = [P1, P2, P3];
    C  = 3e8;
    A  = [1 0 Ts 0; 0 1 0 Ts; 0 0 1 0; 0 0 0 1];
    B  = [(Ts^2)/2 0; 0 (Ts^2)/2; Ts 0; 0 Ts];
    Qu = sigmau * (B * B');
    Qv = sigmav * eye(3);

    Zmat_est   = zeros(4, N);
    EQM        = zeros(1, N);
    DtoP       = zeros(1, N);
    norm_P_est = zeros(1, N);
    sum_e_sq   = 0;
    sum_e      = 0;

    for n = 1:N
        z_pred = A * z_est;
        P_pred = A * P_est * A' + Qu;

        H = zeros(size(Ynoisy,1), 4);
        for j = 1:size(Ynoisy,1)
            d    = z_pred(1:2) - Anchors(:,j);
            dist = norm(d);
            if dist < 1e-6; dist = 1e-6; end
            H(j,:) = (1/C) * [d'/dist, 0, 0];
        end

        y_pred = (1/C) * [norm(z_pred(1:2)-P1); ...
                          norm(z_pred(1:2)-P2); ...
                          norm(z_pred(1:2)-P3)];

        F = H * P_pred * H' + Qv;
        K = P_pred * H' / F;

        z_est = z_pred + K * (Ynoisy(:,n) - y_pred);
        P_est = (eye(4) - K * H) * P_pred;

        Zmat_est(:,n) = z_est;
        e      = norm(Zmat(1:2,n) - z_est(1:2));
        sum_e_sq = sum_e_sq + e^2;
        sum_e    = sum_e    + e;
        EQM(n)        = sum_e_sq / n;
        DtoP(n)       = sum_e    / n;
        norm_P_est(n) = trace(P_est);
    end
end

% --- kalmannet_infer ---
function [Zmat_est, EQM, DtoP] = kalmannet_infer(...
    Zmat, Ynoisy, z_est_init, net, ...
    sigmab, Ts, N, Anchor_position, C, Q, A, Ns)

    R_approx = 1e-12 * eye(Ns);
    Zmat_est = zeros(4, N);
    EQM      = zeros(1, N);
    DtoP     = zeros(1, N);
    sum_e2   = 0;
    sum_e    = 0;

    z_est = z_est_init;
    P_est = 0.01 * eye(4);

    for n = 1:N
        z_pred = A * z_est;
        P_pred = A * P_est * A' + Q;

        H_n    = compute_H(z_pred, Anchor_position, C, Ns);
        y_pred = compute_toa(z_pred, Anchor_position, C, Ns);

        delta_y = Ynoisy(:,n) - y_pred;
        delta_z = z_pred - z_est;

        norm_dy = norm(delta_y);
        norm_dz = norm(delta_z);

        if norm_dy > 1e-20; delta_y_n = delta_y / norm_dy;
        else;               delta_y_n = delta_y; end
        if norm_dz > 1e-10; delta_z_n = delta_z / norm_dz;
        else;               delta_z_n = delta_z; end

        input_n = single([delta_y_n; delta_z_n;
                          log10(norm_dy + 1e-30);
                          log10(norm_dz + 1e-10)]);

        % Réseau prédit la direction normalisée du gain K
        [net, K_norm_pred] = predictAndUpdateState(net, input_n);

        % Gain analytique pour récupérer l'échelle
        S_n          = H_n * P_pred * H_n' + R_approx;
        K_analytical = P_pred * H_n' / S_n;   % 4x3

        % K réseau = direction réseau * norme analytique
        K_vec_pred = double(K_norm_pred);
        K_scale    = norm(K_analytical(:));
        if norm(K_vec_pred) > 1e-20
            K_net = reshape(K_vec_pred / norm(K_vec_pred) * K_scale, 4, Ns);
        else
            K_net = K_analytical;
        end

        % Mise à jour
        z_est = z_pred + K_net * delta_y;
        % Clamp pour éviter divergence numérique
        if norm(z_est(1:2)) > 1e6
            z_est = z_pred;   % fallback sur la prédiction
            P_est = P_pred;
        end
        P_est = (eye(4) - K_net * H_n) * P_pred;

        Zmat_est(:,n) = z_est;
        e      = norm(Zmat(1:2,n) - z_est(1:2));
        sum_e2 = sum_e2 + e^2;
        sum_e  = sum_e  + e;
        EQM(n)  = sum_e2 / n;
        DtoP(n) = sum_e  / n;
    end
end