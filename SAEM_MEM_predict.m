function [predicted_proba] = SAEM_MEM_predict(x_measured, Sigma, alpha, sigma, beta_estimated_SAEM, nb_Sample_mcmc, A, B)
    % Prediction function for binary logistic regression with missing covariates
    % using the SAEM-LMM model.
    %
    % Inputs:
    %   x_measured           : test data matrix (n x T) with possible NaNs
    %   Sigma                : estimated covariance matrix of random effects (q x q)
    %   alpha                : estimated fixed effects for covariate model (r x 1)
    %   sigma                : estimated residual standard deviation
    %   beta_estimated_SAEM  : estimated logistic regression coefficients (p+1 x 1)
    %                          (first element is intercept, followed by p coefficients)
    %   nb_Sample_mcmc       : number of MCMC samples to average over (for missing data)
    %   A, B                 : design matrices for fixed and random effects (T x r, T x q)
    %
    % Output:
    %   predicted_proba      : vector of predicted probabilities for the positive class (n x 1)

    p = size(x_measured, 2);      % number of time points (T)
    n = size(x_measured, 1);
    beta = beta_estimated_SAEM;
    d = 1:p;

    % Compute global parameters of the covariate distribution (from LMM)
    ss = size(B * Sigma * B', 1);
    mu_SAEM = (A * alpha)';                           % mean vector (1 x T)
    Sigma_SAEM = B * Sigma * B' + (sigma^2) * eye(ss); % covariance matrix (T x T)

    predicted_proba = zeros(n, 1);

    for i = 1:n
        if any(isnan(x_measured(i, :)))
            % ---- Missing values present ----
            % Indices of missing and observed entries
            index_miss_i = find(isnan(x_measured(i, :)));
            index_obs_i  = find(~isnan(x_measured(i, :)));
            x_obs_i = x_measured(i, index_obs_i);

            % Conditional distribution of missing given observed (Gaussian)
            mu_miss = mu_SAEM(index_miss_i);
            mu_obs  = mu_SAEM(index_obs_i);
            Sigma_obs_miss = Sigma_SAEM(index_obs_i, index_miss_i);
            Sigma_obs_obs  = Sigma_SAEM(index_obs_i, index_obs_i);
            Sigma_miss_miss = Sigma_SAEM(index_miss_i, index_miss_i);

            % Conditional mean and covariance
            mu_cond = mu_miss + (x_obs_i - mu_obs) / Sigma_obs_obs * Sigma_obs_miss;
            Sigma_cond = Sigma_miss_miss - (Sigma_obs_miss' / Sigma_obs_obs) * Sigma_obs_miss;

            % Ensure symmetry and positive definiteness
            Sigma_cond = (Sigma_cond + Sigma_cond') / 2;
            epsilon = 1e-6;
            if any(eig(Sigma_cond) <= 0)
                Sigma_cond = Sigma_cond + epsilon * eye(size(Sigma_cond));
            end

            % Monte Carlo average of probabilities
            prob_sum = 0;
            for s = 1:nb_Sample_mcmc
                % Draw a sample of missing values
                x_miss_sample = mvnrnd(mu_cond, Sigma_cond);
                % Reconstruct the full covariate vector
                x_complete = x_measured(i, :);
                x_complete(index_miss_i) = x_miss_sample;
                % Compute probability for positive class using logistic model
                eta = beta(1) + x_complete * beta(2:end);
                prob = 1 ./ (1 + exp(-eta));
                prob_sum = prob_sum + prob;
            end
            predicted_proba(i) = prob_sum / nb_Sample_mcmc;

        else
            % ---- No missing values ----
            eta = beta(1) + x_measured(i, :) * beta(2:end);
            predicted_proba(i) = 1 ./ (1 + exp(-eta));
        end
    end
end