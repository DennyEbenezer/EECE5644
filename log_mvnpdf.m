function logp = log_mvnpdf(X, m, C)
% Log-density of N(m, C).  X: N×D, m: D×1, C: D×D (SPD).
    [~,D] = size(X);
    [U,p] = chol(C,'upper');
    if p>0
        epsR = 1e-8 * trace(C) / max(rank(C),1);
        C = C + epsR * eye(D);
        [U,~] = chol(C,'upper');
    end
    Q = (X - m.') / U;                 % N×D
    q = sum(Q.^2, 2);
    cst = D*log(2*pi) + 2*sum(log(diag(U)));
    logp = -0.5*(cst + q);
end
