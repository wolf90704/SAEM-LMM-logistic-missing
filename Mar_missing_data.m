function X_with_missing = Mar_missing_data(X, missing_rate)
    % introduce_mar_missing_data Introduit des valeurs manquantes de type MAR dans une matrice de données.
    %
    % Entrées :
    %   X - Matrice de données (n x p)
    %   missing_rate - Taux de valeurs manquantes (entre 0 et 1)
    %
    % Sorties :
    %   X_with_missing - Matrice de données avec des valeurs manquantes

    % Taille de la matrice d'entrée
    [n, p] = size(X);
    
    % Initialiser la matrice de sortie
    X_with_missing = X; 
    
    % Calculer les probabilités de manquement basées sur la première variable
    % Ici, nous introduisons des NA dans toutes les colonnes en fonction des valeurs de la première colonne
    for j = 1:p
        % La probabilité de manquement dépend des valeurs de la première colonne
        prob_missing = normcdf(X(:, 1)); % Probabilité de manquement basée sur la 1ère variable
        
        % Générer des indices manquants
        is_missing = rand(n, 1) < prob_missing * missing_rate; % Appliquer le taux de manquement
        
        % Remplacer les valeurs par NaN selon les indices manquants
        X_with_missing(is_missing, j) = NaN;
    end
end
