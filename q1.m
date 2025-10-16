% EECE5644 Assignment 1 — Question 1

clear; close all; clc;

%Data generation script
N = 10000; p0 = 0.65; p1 = 0.35;
u = rand(1,N)>=p0; N0 = length(find(u==0)); N1 = length(find(u==1));
mu = [-1/2;-1/2;-1/2]; Sigma = [1,-0.5,0.3;-0.5,1,-0.5;0.3,-0.5,1];
r0 = mvnrnd(mu, Sigma, N0);
figure(1), plot3(r0(:,1),r0(:,2),r0(:,3),'.b'); axis equal, hold on,
mu = [1;1;1]; Sigma = [1,0.3,-0.2;0.3,1,0.3;-0.2,0.3,1];
r1 = mvnrnd(mu, Sigma, N1);
figure(1), plot3(r1(:,1),r1(:,2),r1(:,3),'.r'); axis equal, hold on,
title('Sample Distribution'); xlabel('x_1'); ylabel('x_2'); zlabel('x_3');
legend('Class 0','Class 1'); grid on; view(45,30);

% Prepared arrays
X = [r0; r1];                 % N x 3
L = [zeros(N0,1); ones(N1,1)];

%class parameters 
m0 = [-1/2; -1/2; -1/2];
C0 = [1, -0.5, 0.3; -0.5, 1, -0.5; 0.3, -0.5, 1];
m1 = [1; 1; 1];
C1 = [1, 0.3, -0.2; 0.3, 1, 0.3; -0.2, 0.3, 1];

gamma_from_priors = p0 / p1;          
logGamma = log(gamma_from_priors);

%ERM
logp0 = log_mvnpdf(X, m0, C0);
logp1 = log_mvnpdf(X, m1, C1);
LLR   = logp1 - logp0;               % score = log Λ(x)

[FP_A, TP_A, thrA] = roc_curve(LLR, L);
PerrA = p0*FP_A + p1*(1-TP_A);
[perr_min_A, kA] = min(PerrA);
gamma_min_A = exp(thrA(kA));         % pract gamma

% error at ideal gamma
D_A_star  = (LLR >= logGamma);
TP_A_star = sum(D_A_star==1 & L==1) / sum(L==1);
FP_A_star = sum(D_A_star==1 & L==0) / sum(L==0);
perr_at_gamma_A = p0*FP_A_star + p1*(1-TP_A_star);

figure; plot(FP_A, TP_A, 'LineWidth', 1.6); grid on; axis([0 1 0 1]); hold on;
plot(FP_A(kA), TP_A(kA), 'o', 'MarkerFaceColor','r', 'MarkerEdgeColor','k', 'MarkerSize', 6);
xlabel('False Positive Rate'); ylabel('True Positive Rate'); title('ROC: ERM (True pdf)');

fprintf('Ideal Gamma: %.4f, Min Error: %.4f\n', gamma_from_priors, perr_at_gamma_A);
fprintf('Practical Gamma: %.4f, Min Error: %.4f\n\n', gamma_min_A, perr_min_A);

%Naive Bayes
I3     = eye(3);
logp0I = log_mvnpdf(X, m0, I3);
logp1I = log_mvnpdf(X, m1, I3);
LLR_I  = logp1I - logp0I;

[FP_B, TP_B, thrB] = roc_curve(LLR_I, L);
PerrB = p0*FP_B + p1*(1-TP_B);
[perr_min_B, kB] = min(PerrB);
gamma_min_B = exp(thrB(kB));

D_B_star  = (LLR_I >= logGamma);
TP_B_star = sum(D_B_star==1 & L==1) / sum(L==1);
FP_B_star = sum(D_B_star==1 & L==0) / sum(L==0);
perr_at_gamma_B = p0*FP_B_star + p1*(1-TP_B_star);

figure; plot(FP_B, TP_B, 'LineWidth', 1.6); grid on; axis([0 1 0 1]); hold on;
plot(FP_B(kB), TP_B(kB), 'o', 'MarkerFaceColor','r', 'MarkerEdgeColor','k', 'MarkerSize', 6);
xlabel('False Positive Rate'); ylabel('True Positive Rate'); title('ROC: Naive Bayes ');

fprintf('Ideal Gamma: %.4f, Min Error: %.4f\n', gamma_from_priors, perr_at_gamma_B);
fprintf('Practical Gamma: %.4f, Min Error: %.4f\n\n', gamma_min_B, perr_min_B);

%Fisher LDA
mu0 = mean(X(L==0,:),1)';   
mu1 = mean(X(L==1,:),1)';
S0  = cov(X(L==0,:));       
S1  = cov(X(L==1,:));
Sw  = S0 + S1;                              
w   = Sw \ (mu1 - mu0);
y   = X*w;                                   % 1-D scores

[FP_L, TP_L, thrL] = roc_curve(y, L);
PerrL = p0*FP_L + p1*(1-TP_L);
[perr_min_L, kL] = min(PerrL);
tau_min_L = thrL(kL);

% evaluating error
D_L_star  = (y >= logGamma);
TP_L_star = sum(D_L_star==1 & L==1) / sum(L==1);
FP_L_star = sum(D_L_star==1 & L==0) / sum(L==0);
perr_at_gamma_L = p0*FP_L_star + p1*(1-TP_L_star);

figure; plot(FP_L, TP_L, 'LineWidth', 1.6); grid on; axis([0 1 0 1]); hold on;
plot(FP_L(kL), TP_L(kL), 'o', 'MarkerFaceColor','r', 'MarkerEdgeColor','k', 'MarkerSize', 6);
xlabel('False Positive Rate'); ylabel('True Positive Rate'); title('ROC: Fisher LDA');

fprintf('Ideal Gamma: %.4f, Min Error: %.4f\n', gamma_from_priors, perr_at_gamma_L);
fprintf('Practical Tau: %.4f, Min Error: %.4f\n', tau_min_L, perr_min_L);

%helper roc
function [FPR, TPR, thr] = roc_curve(score, label)
% Sorted-score ROC with cumulative sums
    [s, idx] = sort(score(:), 'descend');
    y = label(idx);
    P = sum(y==1); N = sum(y==0);

    tp_cum = cumsum(y==1);
    fp_cum = cumsum(y==0);

    change = [true; diff(s)~=0];
    tp = tp_cum(change);
    fp = fp_cum(change);

    tp = [0; tp; P];
    fp = [0; fp; N];

    TPR = tp / max(P,1);
    FPR = fp / max(N,1);

    edges = s(change);
    thr = [inf; (edges(1:end-1)+edges(2:end))/2; -inf];
end
