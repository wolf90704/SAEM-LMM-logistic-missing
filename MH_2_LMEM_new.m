function [xs_est] = MH_2_LMEM_new(x_measured, A, B, alpha, Sigma, sigma, beta_SAEM, nb_Sample_mcmc, n, y)
    % Metropolis-Hastings sampler for missing covariate imputation in a linear mixed-effects model
    % Inputs:
    %   x_measured  : matrix of covariates (n x T) with possible NaNs
    %   A           : fixed effects design matrix (T x r)
    %   B           : random effects design matrix (T x q)
    %   alpha       : fixed effect coefficients (r x 1)
    %   Sigma       : covariance matrix of random effects (q x q)
    %   sigma       : residual standard deviation
    %   beta_SAEM   : logistic regression coefficients (p+1 x 1)
    %   nb_Sample_mcmc : number of retained samples after burn-in
    %   n           : number of individuals
    %   y           : binary response vector (n x 1)
    % Output:
    %   xs_est      : matrix with imputed missing values (n x T)

    % Initialization
    d = 1:size(x_measured, 2);                 % column indices
    xs_est_temp = x_measured;                   % temporary copy
    xs_est = x_measured;                         % final output
    acceptance_count = 0;                         % acceptance counter
    BURN = 10;                                    % burn-in iterations
    thinning = 5;                                 % thinning factor

    % Compute global parameters of the covariate distribution
    ss = size(B * Sigma * B', 1);
    mu_SAEM = (A * alpha)';                        % mean vector (1 x T)
    Sigma_SAEM = B * Sigma * B' + (sigma^2) * eye(ss); % covariance matrix

    % Main loop over individuals
    for i = 1:n
        if any(isnan(x_measured(i, :)))            % if missing values exist
            % Indices of missing and observed entries for individual i
            index_miss_i = find(isnan(x_measured(i, :)));
            index_obs_i = d(~ismember(d, index_miss_i));
            x_obs_i = x_measured(i, index_obs_i);

            % Conditional mean and covariance of missing given observed
            [mu_cond_i, Sigma_cond_i] = compute_conditionals(mu_SAEM, Sigma_SAEM, index_obs_i, index_miss_i, x_obs_i);

            % Initialize temporary imputation
            xs_est_temp(i, index_miss_i) = mvnrnd(mu_cond_i, Sigma_cond_i);

            % Storage for thinned samples (optional, here we just use the last imputed value)
            samples = zeros(floor(nb_Sample_mcmc / thinning), length(index_miss_i));

            for s = 1:(BURN + nb_Sample_mcmc)
                % Generate proposal from conditional Gaussian
                x_proposal = mvnrnd(mu_cond_i, Sigma_cond_i);

                % Compute acceptance ratio using the logistic target
                % (target / proposal) evaluated at proposal and current state
                target_prop = logistic_target(x_proposal, beta_SAEM, index_miss_i, index_obs_i, x_obs_i, y(i), mu_cond_i, Sigma_cond_i);
                target_curr = logistic_target(xs_est_temp(i, index_miss_i), beta_SAEM, index_miss_i, index_obs_i, x_obs_i, y(i), mu_cond_i, Sigma_cond_i);

                % Proposal densities (Gaussian)
                prop_prop = mvnpdf(x_proposal, mu_cond_i, Sigma_cond_i);
                prop_curr = mvnpdf(xs_est_temp(i, index_miss_i), mu_cond_i, Sigma_cond_i);

                % Acceptance probability
                if rand < (target_prop / prop_prop) / (target_curr / prop_curr)
                    xs_est_temp(i, index_miss_i) = x_proposal;
                    acceptance_count = acceptance_count + 1;
                end

                % Thinning: store samples after burn-in at regular intervals
                if s > BURN && mod(s - BURN, thinning) == 0
                    samples((s - BURN) / thinning, :) = xs_est_temp(i, index_miss_i);
                end
            end

            % Optionally plot trajectories (commented out to avoid multiple figures)
            % plot_trajectories(samples, index_miss_i);
        end
    end

    % Compute and display acceptance rate
    total_iterations = n * (nb_Sample_mcmc + BURN);
    acceptance_rate = acceptance_count / total_iterations;
    fprintf('Acceptance rate: %.2f%%\n', acceptance_rate * 100);

    % Return the matrix with imputed values
    xs_est = xs_est_temp;
end

% ------------------------------------------------------------------------
function [mu_cond, Sigma_cond] = compute_conditionals(mu, Sigma, index_obs, index_miss, x_obs)
    % Compute conditional mean and covariance of missing variables given observed ones
    % under a multivariate normal distribution.
    %
    % Inputs:
    %   mu          : global mean vector (1 x T)
    %   Sigma       : global covariance matrix (T x T)
    %   index_obs   : indices of observed entries
    %   index_miss  : indices of missing entries
    %   x_obs       : observed values for the individual (row vector)
    % Outputs:
    %   mu_cond     : conditional mean vector (for missing entries)
    %   Sigma_cond  : conditional covariance matrix

    mu_miss = mu(index_miss);
    mu_obs = mu(index_obs);
    Sigma_obs_miss = Sigma(index_obs, index_miss);
    Sigma_obs_obs = Sigma(index_obs, index_obs);
    Sigma_miss_miss = Sigma(index_miss, index_miss);

    % Standard conditional formulas
    mu_cond = mu_miss + (x_obs - mu_obs) / Sigma_obs_obs * Sigma_obs_miss;
    Sigma_cond = Sigma_miss_miss - (Sigma_obs_miss' / Sigma_obs_obs) * Sigma_obs_miss;

    % Ensure symmetry and positive definiteness
    Sigma_cond = (Sigma_cond + Sigma_cond') / 2;
    epsilon = 1e-6;
    if any(eig(Sigma_cond) <= 0)
        Sigma_cond = Sigma_cond + epsilon * eye(size(Sigma_cond));
    end
end

% ------------------------------------------------------------------------
function plot_trajectories(samples, index_miss)
    % Plot the MCMC trajectories for each missing dimension
    figure;
    for dim = 1:size(samples, 2)
        subplot(size(samples, 2), 1, dim);
        plot(samples(:, dim));
        title(['Sample trajectory - Dimension ', num2str(index_miss(dim))]);
        xlabel('Iteration (after burn-in, thinned)');
        ylabel('Value');
    end
end

% ------------------------------------------------------------------------
function val = logistic_target(x, beta, index_miss, index_obs, x_obs, y, mu, Sigma)
    % Compute the unnormalized target density:
    %   p(x_miss | x_obs, y) ∝ p(y | x_miss, x_obs) * p(x_miss | x_obs)
    % where p(y | .) is the logistic regression likelihood and
    % p(x_miss | x_obs) is the conditional Gaussian density.
    %
    % Inputs:
    %   x           : candidate for missing values (row vector)
    %   beta        : logistic regression coefficients (intercept + covariate effects)
    %   index_miss  : indices of missing entries
    %   index_obs   : indices of observed entries
    %   x_obs       : observed values for the individual
    %   y           : binary response (0 or 1)
    %   mu          : conditional mean of missing given observed (from Gaussian)
    %   Sigma       : conditional covariance of missing given observed
    % Output:
    %   val         : unnormalized target density value

    % Linear predictor for logistic model
    eta = beta(1) + x * beta(index_miss + 1) + x_obs * beta(index_obs + 1);
    prob = exp(eta) / (1 + exp(eta));          % probability of success
    likelihood = y * prob + (1 - y) * (1 - prob); % Bernoulli likelihood

    % Conditional Gaussian density for x given observed (proposal distribution)
    gaussian = mvnpdf(x, mu, Sigma);

    % Product (target is proportional to likelihood * Gaussian)
    val = likelihood * gaussian;
end