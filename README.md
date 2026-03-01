# SAEM-LMM: SAEM Algorithm for Logistic Regression with Missing Covariates in Linear Mixed-Effects Models

This repository contains the MATLAB implementation of the **SAEM-LMM** algorithm proposed in the paper:

> *EM Based Inference for Logistic Models with Missing Mixed-Effects Covariates*  
> Mohamed Cherifi, Mohammed Nabil El Korso, Ammar Mesloub

The method combines the EM and SAEM algorithms to estimate parameters of a (binary or multiclass) logistic regression model when the covariates follow a linear mixed-effects model (LMM) and contain missing values. It handles missing data in the covariates by using a Metropolis–Hastings sampler within a stochastic approximation EM framework.

## Features
- Estimation of fixed effects (`alpha`), random effects covariance (`Sigma`), residual variance (`sigma`), and logistic regression coefficients (`beta`).
- Imputation of missing covariate values using a Metropolis–Hastings sampler conditioned on the observed data and the response.
- Prediction on test data with missing values by Monte Carlo averaging over the conditional distribution of the missing covariates.
- Comparison with standard missing data methods: MICE (with PMM and LMM options), MissForest, complete-case analysis, and mean imputation.

## Files
- `main_SAEM_LMM.m` – Main script to run a simulation study (generates synthetic data, applies SAEM-LMM and competing methods, computes performance metrics).
- `SAEM_LMM.m` – Core SAEM-LMM estimation function.
- `SAEM_MEM_predict.m` – Prediction function for test data with possible missing values.
- `MH_2_LMEM_new.m` – Metropolis–Hastings sampler for missing covariates.
- `binary_metrics.m` – Computes binary classification metrics (AUC, accuracy, precision, etc.).
- `generate_mcar.m`, `Mar_missing_data.m` – Functions to generate missing data (MCAR and MAR).
- `MICE_new_binaire.m`, `MICE_test.m` – MICE with predictive mean matching.
- `Missforest_mixed_binary.m`, `y_predict_MissF.m` – MissForest for mixed data.
- `CC_binaire.m` – Complete-case analysis.
- `MeanImputation_binaire.m` – Mean imputation.
- `nearestSPD.m` – Helper to ensure positive-definite matrices.
- Additional utility files: `metric_pred_MEM.m`, `MICE_linear_regression.m`, `Missforest.m`, `sigmoid.m`, `saem_predict.m`.

## Requirements
- MATLAB (tested with R2020b or later)
- Statistics and Machine Learning Toolbox
- (Optional) For MICE-LMM, the `mice` package in R is used; the code calls R via system commands – ensure R is installed with the required packages.

## Quick Start
1. Clone this repository.
2. Open MATLAB and navigate to the repository folder.
3. Run `main_SAEM_LMM.m` to reproduce a simulation example (adjust parameters at the top of the script as needed).

.] = binary_metrics(y_test, pred_proba, threshold);
