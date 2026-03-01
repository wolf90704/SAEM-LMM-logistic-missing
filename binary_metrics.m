function [AUC, Accuracy, Precision, Sensitivity, Specificity, F1_score, Brier_score, Log_score] = binary_metrics(true_labels, predicted_scores, threshold)
    % Calcule les métriques de performance pour le cas binaire
    
    % Binariser les scores prédits en fonction du seuil
    predicted_labels = predicted_scores >= threshold;
    % Calculer les métriques
    TP = sum(true_labels & predicted_labels);  % True Positives
    TN = sum(~true_labels & ~predicted_labels);  % True Negatives
    FP = sum(~true_labels & predicted_labels);  % False Positives
    FN = sum(true_labels & ~predicted_labels);  % False Negatives
    
    % Calculer les métriques
    Accuracy = (TP + TN) / (TP + TN + FP + FN);  % Accuracy
    Precision = TP / (TP + FP);  % Precision
    Sensitivity = TP / (TP + FN);  % Sensitivity (Recall)
    Specificity = TN / (TN + FP);  % Specificity
    
    % Calculer le F1-score
    F1_score = 2 * (Precision * Sensitivity) / (Precision + Sensitivity);
    
    % Calculer le Brier score
    Brier_score = mean((predicted_scores - true_labels).^2);
    
    % Calculer le logarithmic score
     Log_score = -mean(log(predicted_scores));
    % Utiliser perfcurve pour calculer l'AUC
    [~, ~, ~, AUC] = perfcurve(true_labels, predicted_scores, 1);
end