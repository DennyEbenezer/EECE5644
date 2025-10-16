%Question 2

clear; close all; clc; rng(11);

%2D Gaussian model
K  = 4;
pri = 0.25 * ones(1,K);

mu = [ -2 -2;    2 -2;   -2  2;    0  0 ];
S  = zeros(2,2,K);
S(:,:,1) = [0.6  0.05;  0.05 0.6];
S(:,:,2) = [0.7 -0.10; -0.10 0.5];
S(:,:,3) = [0.6  0.00;  0.00 0.7];
S(:,:,4) = [2.2  1.00;  1.00 1.8];

%data generation
N = 10000;
Ltrue = randsample(1:K, N, true, pri);  % true labels (N×1)
Ltrue = Ltrue(:);
X = zeros(N,2);
for j = 1:K
    nj = sum(Ltrue==j);
    if nj>0, X(Ltrue==j,:) = mvnrnd(mu(j,:), S(:,:,j), nj); end
end

logPxgL = zeros(N,K);
for j = 1:K
    logPxgL(:,j) = log_mvnpdf(X, mu(j,:).', S(:,:,j));  % N×1
end
logJoint = logPxgL + log(pri);             % N×K : log p(x,L=j)
logPx    = logsumexp_rows(logJoint);       % N×1
post     = exp(logJoint - logPx);          % N×K

% MAP under 0–1 loss
[~, Dmap] = max(post, [], 2); Dmap = Dmap(:);

% confusion matrix
CM = zeros(K,K);
for j = 1:K
    idx = (Ltrue==j); nj = sum(idx);
    if nj==0, continue; end
    for i = 1:K
        CM(i,j) = sum(Dmap(idx)==i) / nj;
    end
end
disp('Confusion matrix:');
disp(CM);

% scatterplot- marker by class, color by correctness
mk = {'o','^','s','d'};
figure; hold on; grid on;
for j = 1:K
    idx  = (Ltrue==j);  idx  = idx(:);
    good = idx & (Dmap==j); good = good(:);
    bad  = idx & (Dmap~=j); bad  = bad(:);

    if any(good)
        scatter(X(good,1), X(good,2), 13, 'Marker', mk{j}, ...
            'MarkerFaceColor',[0 0.6 0], 'MarkerEdgeColor','none');
    end
    if any(bad)
        scatter(X(bad,1),  X(bad,2),  13, 'Marker', mk{j}, ...
            'MarkerFaceColor',[0.85 0 0], 'MarkerEdgeColor','none');
    end
end
xlabel('x_1'); ylabel('x_2');
title('MAP: green=correct, red=incorrect');
legend('c1 ok','c1 no','c2 ok','c2 no','c3 ok','c3 no','c4 ok','c4 no', ...
       'Location','bestoutside');

Lambda = [ 0  10  10 100;
           1   0  10 100;
           1   1   0 100;
           1   1   1   0];

% expected risk for each decision 
Risk = post * Lambda.';                   % N×K
avgMinRisk = mean(min(Risk,[],2));        % sample average minimum risk
fprintf('Average minimum expected risk (ERM with Λ) = %.6f\n', avgMinRisk);
