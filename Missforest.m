function X_imputed_mice_rf = Missforest(X, max_iterations)
    [n, p] = size(X);
    X_imputed_rf = X;  % Create a copy of X

    % Initial imputation: mean for continuous and mode for binary or multiclass variables
    for l = 1:p
        unique_vals = unique(X(~isnan(X(:, l)), l));
        if all(ismember(unique_vals, [0, 1]))  % Binary variable
            mode_value = mode(X(~isnan(X(:, l)), l));  % Compute mode (0 or 1)
            X_imputed_rf(isnan(X(:, l)), l) = mode_value;
        elseif length(unique_vals) > 2 && all(unique_vals == round(unique_vals))  % Multiclass variable
            % Impute with the most frequent class (mode)
            mode_value = mode(X(~isnan(X(:, l)), l));  % Mode for multiclass
            X_imputed_rf(isnan(X(:, l)), l) = mode_value;
        else  % Continuous variable
            mean_value = nanmean(X(:, l));  % Compute mean for continuous variables
            X_imputed_rf(isnan(X(:, l)), l) = mean_value;
        end
    end

    X_imputed_mice_rf = X_imputed_rf;

    for iteration = 1:max_iterations
        for variable = 1:p
            % Temporarily remove the previously imputed values in the selected column
            X_imputed_mice_rf(isnan(X(:, variable)), variable) = NaN;

            % Prepare predictors: all other columns except the target variable
            observed_train = X_imputed_mice_rf(~isnan(X(:, variable)), 1:p ~= variable);
            observed_predict = X_imputed_mice_rf(isnan(X(:, variable)), 1:p ~= variable);

            % Target values for training (observed entries of the target variable)
            missing = X_imputed_mice_rf(~isnan(X(:, variable)), variable);
            unique_vals = unique(X(~isnan(X(:, variable)), variable));

            if ~isempty(observed_train) && ~isempty(observed_predict)
                if all(ismember(unique_vals, [0, 1]))  % Binary variable
                    % Use Random Forest for binary classification
                    rf_model = TreeBagger(50, observed_train, missing, 'Method', 'classification');
                    imputedValues = predict(rf_model, observed_predict);
                    % Convert predicted values (cell array of strings) to numeric 0/1
                    imputedValues = str2double(imputedValues);
                    X_imputed_mice_rf(isnan(X(:, variable)), variable) = round(imputedValues);  % Round to 0 or 1

                elseif length(unique_vals) > 2 && all(unique_vals == round(unique_vals))  % Multiclass variable
                    % Use Random Forest for multiclass classification
                    rf_model = TreeBagger(50, observed_train, missing, 'Method', 'classification');
                    imputedClass = predict(rf_model, observed_predict);
                    % Convert predicted class strings to numeric categories
                    X_imputed_mice_rf(isnan(X(:, variable)), variable) = str2double(imputedClass);

                else  % Continuous variable
                    % Use Random Forest for regression of continuous variables
                    rf_model = TreeBagger(50, observed_train, missing, 'Method', 'regression');
                    imputedValues = predict(rf_model, observed_predict);
                    % Update imputed dataset for continuous variables
                    X_imputed_mice_rf(isnan(X(:, variable)), variable) = imputedValues;
                end
            end
        end
    end
end