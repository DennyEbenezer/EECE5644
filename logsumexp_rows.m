function s = logsumexp_rows(A)
% Row-wise log-sum-exp: s(n) = log(sum_k exp(A(n,k))).
    amax = max(A, [], 2);
    s = amax + log(sum(exp(A - amax), 2));
end
