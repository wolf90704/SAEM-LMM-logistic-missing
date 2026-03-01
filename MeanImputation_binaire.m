function [Beta,se,log_lik,y_pred,X_imputed_train] = MeanImputation_binaire(X_train, y_train, X_test)
p = size(X_train,2);
n = size(X_train,1);

% Impute missing values with mean
X_imputed_train = X_train;
for j = 1:p
    col_mean_tr = nanmean(X_train(:,j));
    ligne_nanIndices = isnan(X_train(:, j));
    X_imputed_train(ligne_nanIndices, j) = col_mean_tr;
end
X_imputed_test = X_test;


for j = 1:p
    col_mean_te = nanmean(X_test(:,j));
    ligne_nanIndices1 = isnan(X_test(:, j));
    X_imputed_test(ligne_nanIndices1, j) = col_mean_te;
end




% Estimate beta using maximum likelihood
     mdl       = fitglm (X_imputed_train,y_train,'Distribution','binomial');
    
     Beta     = mdl.Coefficients{1:p+1, 1};
     se       = mdl.Coefficients{1:p+1, 2};
     log_lik  = mdl.LogLikelihood ;
     
     
    % Prédiction sur les données de test
    y_pred = predict(mdl, X_imputed_test); 


end
