% Simulation parameters
n = 100;           % Number of individuals
p = 2;              % Number of fixed effect covariates (dimension of A_i * alpha)
q = 2;              % Number of random effect covariates (dimension of B_i * z_i)
T = 4;              % Number of temporal observations per individual
num_class = 2 ; 
nb_Sample_mcmc = 30 ; 
threshold = 0.5 ; 
MC =  1; 
% Parameters for fixed and random effects
alpha   = [0.5; -0.3];          % Fixed effect coefficients (p x 1)
%beta   = [1, 0.3, 0.9, -0.2, 0.1, -0.6, 0.3, 0.1, 0.5, -1, 0.7]';
beta    = [0.5; -0.4; 0.6; -0.2;  0.9]; % Intercept + covariate coefficients

Sigma_z = [0.5, 0.1; 0.1, 0.3];     % Covariance matrix for random effects
sigma_e = 1;                         % Standard deviation of the random error

% Generate multivariate random effects for each individual
rng(1); % Fix the seed for reproducibility
z = mvnrnd([0, 0], Sigma_z, n)'; % Random effects for each individual (q x n)

% Matrix for fixed effects
A = [ones(T, 1), (1:T)']; % Constant and linear trend

% Matrix for random effects
%B = [ones(T, 1), (0:T-1)']; % Constant effect and linear random effect

% Initialize matrices to store results across time points
x_i = zeros(n, T);               % Covariates for each individual at each time point (T x n)
p_y = zeros(n,1);                % Success probabilities for each individual at each time point
Y   = zeros(n, 1);      
B = A ; 
% Response variable for each individual
for mc = 1 : MC
% Loop over each individual
for i = 1:n
    
    
    % Generate the random error e_i for each time point
    e_i = sigma_e * randn(T, 1); % Random error for each observation at each time point

    % Calculate x_i according to the linear model for each time point (T x 1)
    x_i(i, :) = (A * alpha + B * z(:, i) + e_i)'; % x_i is now a 1 x T vector for each individual

    % Compute the probabilities of success with the logistic model for each time point
    eta = beta(1) + x_i(i, :) * beta(2:end); % Linear predictor with intercept and covariates
    p_y(i, :) = 1 ./ (1 + exp(-eta));        % Probability of success for each observation

    % Generate the response variable Y (success or failure) based on probability p_y
    Y(i) = binornd(1, p_y(i, :));      % Use mean probability across time points for individual response
end

% Define training and test proportions
trainRatio = 0.75;
% Randomly shuffled indices
rng(42); % For reproducibility
indices = randperm(n);

% Split indices for training and test
numTrain     = round(trainRatio * n);
trainIndices = indices(1:numTrain);
testIndices  = indices(numTrain+1:end);

% Split data
dataTrain = x_i(trainIndices, :); % Training set
dataTest  = x_i(testIndices, :);   % Test set
y_train   = Y(trainIndices);
y_test    = Y(testIndices);

% Generate data with missing values using a 30% MCAR pattern
data_missing_train = generate_mcar(dataTrain, 0.1);
data_missing_test  = generate_mcar(dataTest, 0.1);
%data_missing_train = Mar_missing_data(dataTrain, 0.3);
%data_missing_test  = Mar_missing_data(dataTest, 0.3);

%% SAEM_ME
% Estimation of model parameters using the SAEM algorithm
[beta_estimated_SAEM_ME(:,mc), Sigma(:,:,mc), Alpha(:,mc), sigma(:,:,mc), log_lik_SAEM_ME(mc)] = SAEM_LMM(data_missing_train, y_train, A, B);
[pred] = SAEM_MEM_predict(data_missing_test, Sigma(:,:,mc), Alpha(:,mc), sigma(:,:,mc), beta_estimated_SAEM_ME(:,mc), nb_Sample_mcmc, A, B);
[AUC_saem_me(mc), Accuracy_saem_me(mc), Precision_saem_me(mc), Sensitivity_saem_me(mc), Specificity_saem_me(mc), F1_score_saem_me(mc), Brier_score_saem_me(mc), log_score_saem_me(mc)] = binary_metrics(y_test, pred, threshold);


%% MICE
[mdl_mice, Beta_mice(:,mc), se_mice(:,mc), log_lik_mice(mc)] = MICE_new_binaire(data_missing_train, y_train);
[X_imputed_mice] = MICE_test(data_missing_test);
y_pred_mice = predict(mdl_mice, X_imputed_mice);
[AUC_mice(mc), Accuracy_mice(mc), Precision_mice(mc), Sensitivity_mice(mc), Specificity_mice(mc), F1_score_mice(mc),Brier_score_mice(mc), log_score_mice(mc)] = binary_metrics(y_test, y_pred_mice, threshold);

%% Missforest
[mdl_miss, Beta_forest(:,mc), se_forest(:,mc), log_lik_forest(mc)] = Missforest_mixed_binary(data_missing_train, y_train);
y_predict_MissForest = y_predict_MissF(data_missing_test, Beta_forest(:,mc));
[AUC_Mforest(mc), Accuracy_Mforest(mc), Precision_Mforest(mc), Sensitivity_Mforest(mc), Specificity_Mforest(mc), F1_score_Mforest(mc), Brier_score_Mforest(mc), Log_score_Mforest(mc)] = binary_metrics(y_test, y_predict_MissForest, threshold);

%% CC (Complete Case)
[Beta_cc(:,mc),mdl_cc ,se_cc(:,mc), log_lik_cc(mc)] = CC_binaire(data_missing_train, y_train, data_missing_test, y_test);
y_pred_CC = predict(mdl_cc, X_imputed_mice);

%% MEAN
[Beta_mean(:,mc), se_mean(:,mc), log_lik_mean(mc), y_pred] = MeanImputation_binaire(data_missing_train, y_train, data_missing_test);
[AUC_mean(mc), Accuracy_mean(mc), Precision_mean(mc), Sensitivity_mean(mc), Specificity_mean(mc), F1_score_mean(mc),Brier_score_Mean(mc), Log_score_Mean(mc)] = binary_metrics(y_test, y_pred, threshold);

%% Full Case
% Fit logistic regression model on complete cases
mdl_ful = fitglm(dataTrain, y_train, 'Distribution', 'binomial');

% Extract estimated coefficients and standard errors
Beta_ful(:,mc) = mdl_ful.Coefficients.Estimate;
se_ful(:,mc) = mdl_ful.Coefficients.SE;
log_lik_ful(mc) = mdl_ful.LogLikelihood;

y_pred_ful{mc} = predict(mdl_ful, dataTest);



end