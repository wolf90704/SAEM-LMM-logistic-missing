% Listes des métriques collectées pour chaque méthode
metrics = {'AUC', 'Accuracy', 'Precision', 'Sensitivity', 'Specificity', 'F1_score', 'Brier_score', 'Log_score'};

% Collecte des données des métriques pour chaque méthode (ligne = méthode, colonne = métrique)
metric_data = {
    AUC_saem_me, Accuracy_saem_me, Precision_saem_me, Sensitivity_saem_me, Specificity_saem_me, F1_score_saem_me, Brier_score_saem_me, log_score_saem_me;
    AUC_mice, Accuracy_mice, Precision_mice, Sensitivity_mice, Specificity_mice, F1_score_mice, Brier_score_mice, log_score_mice;
    AUC_Mforest, Accuracy_Mforest, Precision_Mforest, Sensitivity_Mforest, Specificity_Mforest, F1_score_Mforest, Brier_score_Mforest, Log_score_Mforest;
    AUC_mean, Accuracy_mean, Precision_mean, Sensitivity_mean, Specificity_mean, F1_score_mean, Brier_score_Mean, Log_score_Mean
};

% Noms des méthodes
method_names = {'SAEM', 'MICE', 'MissForest', 'Mean'};

% Taille des simulations Monte Carlo (à définir si inconnu)
MC = 100; % Exemple : 100 simulations (doit correspondre à vos données)

% Création des figures pour chaque métrique
for m = 1:length(metrics)
    figure;
    metric_name = metrics{m}; % Nom de la métrique

    % Initialisation des valeurs pour la métrique actuelle
    metric_values = zeros(MC, length(method_names)); % Préallocation : MC lignes, 4 colonnes

    for method = 1:length(method_names)
        % Extraction des données pour la méthode et la métrique actuelles
        data = metric_data{method, m};

        % Vérification et correction des dimensions
        if isempty(data)
            metric_values(:, method) = NaN(MC, 1); % Remplir avec NaN si données manquantes
        elseif size(data, 1) == MC && size(data, 2) == 1
            metric_values(:, method) = data; % Pas de modification si \( MC \times 1 \)
        elseif size(data, 1) == 1 && size(data, 2) == MC
            metric_values(:, method) = data'; % Transposer si \( 1 \times MC \)
        else
            warning(['Dimensions incorrectes pour la méthode ', method_names{method}, ...
                     ', métrique ', metric_name]);
            metric_values(:, method) = NaN(MC, 1); % Remplir avec NaN en cas d'erreur
        end
    end

    % Tracer les boxplots
    boxplot(metric_values, 'Labels', method_names);
    title(['Boxplot de ', metric_name]);
    ylabel(metric_name);
    grid on;

    % Ajuster la taille de la figure
    set(gcf, 'Position', [100, 100, 800, 400]);
end
% Noms des méthodes
method_names = {'SAEM', 'MICE', 'MissForest', 'Mean'};

% Liste des métriques
metrics = {'Accuracy', 'AUC', 'LogScore', 'BrierScore'};

% Données des métriques pour chaque méthode
metric_data = {
    Accuracy_saem_me, AUC_saem_me, log_score_saem_me, Brier_score_saem_me;
    Accuracy_mice, AUC_mice, log_score_mice, Brier_score_mice;
    Accuracy_Mforest, AUC_Mforest, Log_score_Mforest, Brier_score_Mforest;
    Accuracy_mean, AUC_mean, Log_score_Mean, Brier_score_Mean
};

% Dimensions de Monte Carlo (MC)
MC = 100; % Exemple : nombre de simulations Monte Carlo

% Initialisation de la figure
figure;

% Boucle sur chaque métrique
for m = 1:length(metrics)
    metric_name = metrics{m}; % Nom de la métrique
    
    % Préparation des données pour la métrique actuelle
    metric_values = zeros(MC, length(method_names)); % MC lignes, 4 colonnes
    for method = 1:length(method_names)
        data = metric_data{method, m};
        
        % Vérification des dimensions des données
        if isempty(data)
            metric_values(:, method) = NaN(MC, 1); % Remplir avec NaN si données manquantes
        elseif size(data, 1) == 1 && size(data, 2) == MC
            metric_values(:, method) = data'; % Transposer si \(1 \times MC\)
        elseif size(data, 2) == 1
            metric_values(:, method) = data; % Ajouter directement si déjà \(MC \times 1\)
        else
            warning(['Dimensions incorrectes pour la méthode ', method_names{method}, ...
                     ', métrique ', metric_name]);
            metric_values(:, method) = NaN(MC, 1); % Remplir avec NaN
        end
    end
    
    % Création d'un sous-graphe pour la métrique actuelle
    subplot(2, 2, m); % Diviser la figure en une grille de 2x2
    boxplot(metric_values, 'Labels', method_names);
    ylabel(metric_name);
    grid on;
end

% Ajuster la taille de la figure
set(gcf, 'Position', [100, 100, 1200, 800]);
