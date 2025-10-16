%Question 3

clear; close all; clc;

%wine
wine_csv = fullfile(pwd,'winequality-white.csv');
T  = readtable(wine_csv,'Delimiter',';');

Xw = T{:,1:11};            % 11 features
yw = T{:,12};              
yw = yw(:);
Xw = zscore(Xw);

alpha_grid_wine = [0, 0.01, 0.05, 0.1, 0.2, 0.5];
[perr_w, CM_w, alpha_w] = gaussian_cls_with_alpha_sweep(Xw, yw, alpha_grid_wine);

disp('Wine (white): Confusion matrix:'); disp(CM_w);
fprintf('Wine (white):  chosen alpha = %.4f, P(error) = %.4f\n\n', alpha_w, perr_w);

%PCA
[~, scoreW, ~, ~, explW] = pca(Xw,'NumComponents',2);
figure; hold on; grid on;
yw_num = double(yw);
clsW = unique(yw_num);
Cmap = lines(numel(clsW));
for k = 1:numel(clsW)
    idx = (yw_num == clsW(k));
    scatter(scoreW(idx,1), scoreW(idx,2), 6, ...
        'Marker','o','MarkerFaceColor',Cmap(k,:), 'MarkerEdgeColor','none');
end
xlabel(sprintf('PC1 (%.1f%%)', explW(1)));
ylabel(sprintf('PC2 (%.1f%%)', explW(2)));
title('Wine (white)-PCA');
legend(string(clsW), 'Location','bestoutside'); hold off;

%uci har

cands_X = { ...
    fullfile(pwd,'UCI HAR Dataset','train','X_train.txt'), ...
    fullfile(pwd,'UCI HAR Dataset','train','X_train'), ...
    fullfile(pwd,'UCI HAR Dataset','UCI HAR Dataset','train','X_train.txt'), ...
    fullfile(pwd,'UCI HAR Dataset','UCI HAR Dataset','train','X_train') };
cands_y = { ...
    fullfile(pwd,'UCI HAR Dataset','train','y_train.txt'), ...
    fullfile(pwd,'UCI HAR Dataset','train','y_train'), ...
    fullfile(pwd,'UCI HAR Dataset','UCI HAR Dataset','train','y_train.txt'), ...
    fullfile(pwd,'UCI HAR Dataset','UCI HAR Dataset','train','y_train') };
Xtr_path = ''; ytr_path = '';
for p = cands_X, if exist(p{1},'file'), Xtr_path = p{1}; break; end, end
for p = cands_y, if exist(p{1},'file'), ytr_path = p{1}; break; end, end
if isempty(Xtr_path) || isempty(ytr_path)
    error('Could not find X_train / y_train under the expected HAR folders.');
end

Xh = readmatrix(Xtr_path);     
yh = readmatrix(ytr_path);      
yh = yh(:);
Xh = zscore(Xh);

alpha_grid_har = [0, 0.005, 0.01, 0.02, 0.05, 0.1];
[perr_h, CM_h, alpha_h] = gaussian_cls_with_alpha_sweep(Xh, yh, alpha_grid_har);

disp('HAR (train): Confusion matrix'); disp(CM_h);
fprintf('HAR (train):  chosen alpha = %.4f, P(error) = %.4f\n\n', alpha_h, perr_h);

%PCA
[~, scoreH, ~, ~, explH] = pca(Xh,'NumComponents',2);
figure; hold on; grid on;
yh_num = double(yh);
clsH = unique(yh_num);
Cmap = lines(numel(clsH));
for k = 1:numel(clsH)
    idx = (yh_num == clsH(k));
    scatter(scoreH(idx,1), scoreH(idx,2), 6, ...
        'Marker','o','MarkerFaceColor',Cmap(k,:), 'MarkerEdgeColor','none');
end
xlabel(sprintf('PC1 (%.1f%%)', explH(1)));
ylabel(sprintf('PC2 (%.1f%%)', explH(2)));
title('UCI HAR (train)-PCA');
legend("Act "+string(clsH), 'Location','bestoutside'); hold off;

%alpha sweep
function [perr_best, CM_best, alpha_best] = gaussian_cls_with_alpha_sweep(X, y, alpha_grid)
% Return alpha with lowest error on the given data.
    perr_best = inf; alpha_best = alpha_grid(1); CM_best = [];
    for a = alpha_grid
        [perr, CM] = gaussian_classifier(X, y, a);
        if perr < perr_best
            perr_best  = perr;
            alpha_best = a;
            CM_best    = CM;
        end
    end
end

%classifier
function [perr, CM] = gaussian_classifier(X, y, alpha)
%Ck_reg = Ck + lambda*I,  lambda = alpha * mean(positive eigs(Ck))
    y = y(:);
    classes = unique(y);
    K = numel(classes);
    [N, D] = size(X);

    pri = zeros(K,1);
    mu  = zeros(D,K);
    Sig = zeros(D,D,K);

    for k = 1:K
        idx = (y == classes(k));
        pri(k) = mean(idx);
        Xk = X(idx,:);
        mu(:,k) = mean(Xk,1).';
        Ck = cov(Xk);
        ev = eig(Ck); ev = ev(ev > eps);
        if isempty(ev), lam = 0; else, lam = alpha * mean(ev); end
        Sig(:,:,k) = Ck + lam * eye(D);
    end

    logPxgL = zeros(N,K);
    for k = 1:K
        logPxgL(:,k) = log_mvnpdf(X, mu(:,k), Sig(:,:,k));
    end
    logJoint = logPxgL + log(pri.');     % N×K
    logPx    = logsumexp_rows(logJoint); % N×1
    post     = exp(logJoint - logPx);    % N×K

    % decisions
    [~, idxhat] = max(post, [], 2);
    yhat = classes(idxhat);

    % confusion: rows=Decision i, cols=True j
    CM = zeros(K,K);
    for j = 1:K
        col = (y == classes(j)); denom = sum(col);
        if denom == 0, continue; end
        for i = 1:K
            CM(i,j) = sum(yhat(col) == classes(i)) / denom;
        end
    end
    perr = mean(yhat ~= y);
end
