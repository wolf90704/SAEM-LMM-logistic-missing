function [mdl_miss, Beta, se, log_lik_] = Missforest_mixed_binary(X, y)

    max_iterations = 100;

    % Perform missing data imputation using MissForest
    X_imputed_mice_forest = Missforest(X, max_iterations);

    % Estimate regression coefficients using Maximum Likelihood
    % Fit a logistic regression model (binomial distribution)

    mdl_miss = fitglm(X_imputed_mice_forest, y, 'Distribution', 'binomial');
    
    % Extract estimated coefficients and their standard errors
    Beta      = mdl_miss.Coefficients.Estimate;
    se        = mdl_miss.Coefficients.SE;

    % Extract log-likelihood value of the fitted model
    log_lik_  = mdl_miss.LogLikelihood;

end