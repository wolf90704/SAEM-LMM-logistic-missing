function [Beta,mdl, se, log_lik] = CC_binaire(X_train, y_train, X_test,y_test)
    % Supprimer les lignes contenant des NaN
    p              = size(X_train , 2 ) ;
    nan_rows_train = any(isnan(X_train), 2);
    nan_rows_test = any(isnan(X_test), 2);
    
    X_train = X_train(~nan_rows_train, :);
    y_train = y_train(~nan_rows_train);
    X_test = X_test(~nan_rows_test, :);
    y_test =  y_test(~nan_rows_test);
    % Estimate beta using maximum likelihood
    
    
    
     mdl       = fitglm (X_train,y_train,'Distribution','binomial');
    
     Beta     = mdl.Coefficients{1:p+1, 1};
     se       = mdl.Coefficients{1:p+1, 2};
     log_lik  = mdl.LogLikelihood ;
% Prédiction sur les données de test
    y_pred = predict(mdl, X_test);
    
end