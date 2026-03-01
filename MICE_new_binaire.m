function [mdl_mice,Beta,se,log_lik_] = MICE_new_binaire(X,y)
max_iterations = 100 ;
X_imputed_mice = MICE_linear_regression(X, max_iterations);

 % Ajustement du modèle de régression logistique
    mdl_mice = fitglm(X_imputed_mice, y, 'Distribution', 'binomial');
    
    % Extraction des coefficients estimés et des erreurs standard
    Beta         = mdl_mice.Coefficients.Estimate;
    se            = mdl_mice.Coefficients.SE;
    log_lik_    = mdl_mice.LogLikelihood;
