function [beta_estimated_SAEM, Sigma, Alpha, sigma, logLikelihood] = SAEM_LMM(X, y, A, B)
    % ME_SAEM_binaire - SAEM algorithm for binary logistic regression with
    %                   missing covariates following a linear mixed-effects model.
    %
    % Inputs:
    %   X - matrix of covariates (n x p) with possible missing values (NaN)
    %   y - binary response vector (n x 1)
    %   A - fixed effects design matrix (T x r)
    %   B - random effects design matrix (T x q)
    %
    % Outputs:
    %   beta_estimated_SAEM - estimated fixed effect coefficients (p+1 x 1)
    %   Sigma - estimated covariance matrix of random effects (q x q)
    %   Alpha - estimated fixed effect coefficients for the covariate model (r x 1)
    %   sigma - estimated residual standard deviation
    %   logLikelihood - final log-likelihood value

    p = size(X, 2);
    n = size(X, 1);
    q = size(B, 2);
    r = size(A, 2);
    
    % Initial values
    Sigma  = eye(q);
    Alpha  = zeros(r, 1);
    sigma  = 1;
    S1_hat = 0;
    S2_hat = 0;
    S3_hat = 0;

    %% MI: Mean imputation for warm start
    X_imputed = X;
    for j = 1:p
        col_mean = nanmean(X(:, j));
        nan_idx = isnan(X(:, j));
        X_imputed(nan_idx, j) = col_mean;
    end

    mdl = fitglm(X_imputed, y, 'Distribution', 'binomial');
    beta_estimated_meanImp = mdl.Coefficients{1:end, 1};

    %% SAEM parameters
    maxIter = 100;               % Maximum number of iterations
    tol = 1e-4;                  % Tolerance for convergence
    beta_estimated_SAEM = beta_estimated_meanImp;
    tau_SA_control = 1;
    nb_Sample_mcmc = 1;          % Number of MCMC samples (can be increased)
    converged = false;
    logLik_old = -inf;

    for iter = 1:maxIter
        fprintf('Iter = %d\n', iter);
        
        % Stochastic Approximation step size
        if iter > 20
            SA_step = iter^(-tau_SA_control);
        else
            SA_step = 1;
        end

        % Check if there are any missing values
        if ~any(isnan(X(:)))
            disp('No missing data detected. Exiting.');
            break;
        end

        %% Simulation step (S-step): draw missing covariates
        [xs_est] = MH_2_LMEM_new(X, A, B, Alpha, Sigma, sigma, ...
                                  beta_estimated_SAEM, nb_Sample_mcmc, n, y);

        %% Compute posterior quantities for random effects
        psi_i = inv(inv(Sigma) + (B' * B) / sigma^2);   % Common precision matrix

        % Initialize sufficient statistics
        S1_tilde = 0;
        S2_tilde = 0;
        S3_tilde = 0;

        for i = 1:n
            mu_i = psi_i * B' * (xs_est(i, :)' - A * Alpha) / sigma^2;
            S1_tilde = S1_tilde + A' * (xs_est(i, :)' - B * mu_i);
            residual = xs_est(i, :)' - A * Alpha - B * mu_i;
            S2_tilde = S2_tilde + residual' * residual + trace(B' * B * psi_i);
            S3_tilde = S3_tilde + psi_i + mu_i * mu_i';
        end

        %% Stochastic approximation update
        S1_hat = S1_hat + SA_step * (S1_tilde - S1_hat);
        S2_hat = S2_hat + SA_step * (S2_tilde - S2_hat);
        S3_hat = S3_hat + SA_step * (S3_tilde - S3_hat);

        %% Maximization step (M-step)
        Alpha = inv(n * (A' * A)) * S1_hat;          % Update Alpha
        sigma = sqrt(S2_hat / (p * n));              % Update sigma
        Sigma = S3_hat / n;                           % Update Sigma

        % Update logistic regression coefficients
        mdl = fitglm(xs_est, y, 'Distribution', 'binomial');
        beta_new = mdl.Coefficients{1:end, 1};
        logLikelihood = mdl.LogLikelihood;

        % Smooth update of beta
        beta_estimated_SAEM = (1 - SA_step) * beta_estimated_SAEM + SA_step * beta_new;

        % Display current estimates
        disp(beta_estimated_SAEM);

        %% Convergence check
        if iter > 1
            beta_change = norm(beta_estimated_SAEM - beta_new) / (norm(beta_new) + eps);
            lik_change  = abs(logLikelihood - logLik_old) / (abs(logLikelihood) + eps);
            if beta_change < tol && lik_change < tol
                converged = true;
                break;
            end
        end
        logLik_old = logLikelihood;
    end

    if ~converged
        fprintf('Maximum iterations (%d) reached without convergence.\n', maxIter);
    end
end