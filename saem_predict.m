function [pred] = saem_predict(x_measured, mu_SAEM, Sigma_SAEM, weights_SAEM, beta_SAEM, nb_Sample_mcmc, num_class)
    p = size(x_measured, 2);
    n = size(x_measured, 1);
    beta = beta_SAEM;
    d = 1:p;
    xs_estt = x_measured;
    K = length(weights_SAEM);
    xs_est = x_measured;
    theta.tau = weights_SAEM;
    theta.mu = mu_SAEM';
    theta.Sigma = Sigma_SAEM;

    z = 1;
  
    pred = zeros(n, num_class);

    for i = 1:n
        if any(isnan(x_measured(i, :)))
            index_miss_i = find(isnan(x_measured(i, :)));
            index_obs_i = d(setdiff(1:p, index_miss_i));
            x_obs_i = x_measured(i, index_obs_i);
            
            means = zeros(K, length(index_miss_i));
            covariances = zeros(length(index_miss_i), length(index_miss_i), K);
            
            for j = 1:K
                mu_miss_i = mu_SAEM(j, index_miss_i);
                mu_obs_i = mu_SAEM(j, index_obs_i);
                Sigma_obs_miss_i = Sigma_SAEM(index_obs_i, index_miss_i, j);
                Sigma_miss_obs_i = Sigma_obs_miss_i';
                Sigma_obs_obs_i = Sigma_SAEM(index_obs_i, index_obs_i, j);
                Sigma_miss_miss_i = Sigma_SAEM(index_miss_i, index_miss_i, j);
                
                mu_cond_i = mu_miss_i + (x_obs_i - mu_obs_i) * inv(Sigma_obs_obs_i) * Sigma_obs_miss_i;
                Sigma_cond_i = Sigma_miss_miss_i - Sigma_miss_obs_i * inv(Sigma_obs_obs_i) * Sigma_obs_miss_i;
                
                % Vérifier si Sigma_cond_i est symétrique et définie positive
                if ~issymmetric(Sigma_cond_i) || any(eig(Sigma_cond_i) <= 0)
                    % Si non, utiliser la fonction nearestSPD pour la rendre symétrique et définie positive
                    Sigma_cond_i = nearestSPD(Sigma_cond_i);
                end
                
                means(j, :)          = mu_cond_i;
                covariances(:, :, j) = Sigma_cond_i;
            end

       %     mu_cond    = means(z(i), :);
       %     Sigma_cond = covariances(:, :, z(i));
            
            mu_cond     = mu_cond_i;
            Sigma_cond  =Sigma_cond_i ;
            
             for s = 1:nb_Sample_mcmc
                xs_estt(i, index_miss_i) = mvnrnd(mu_cond, Sigma_cond);
                xs_est(:, :, s) = x_measured;               
                xs_est(i, index_miss_i, s) = xs_estt(i, index_miss_i); 
            end
            
            
            
            totalProbabilities1 = 0;
            totalProbabilities2 = 0;
            for s = 1:nb_Sample_mcmc
                % Calcul des probabilités pour cet échantillon i
                probabilities_s = mnrval(beta, xs_est(i, :, s));

                % Ajout des probabilités à la somme totale
                totalProbabilities1 = totalProbabilities1 + probabilities_s(1);
                totalProbabilities2 = totalProbabilities2 + probabilities_s(2);

            end
            pred(i,1) = totalProbabilities1/nb_Sample_mcmc ;
            pred(i,2) = totalProbabilities1/nb_Sample_mcmc ; 
        
             else
            % Prédiction sur les données 
            pred(i,:) = mnrval(beta, x_measured(i,:));
        end  
    end
end