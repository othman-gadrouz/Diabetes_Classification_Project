# ============================================================
# DIABETES CLASSIFICATION WITH R AND SHINY
# Training and evaluation pipeline
# Course: Machine Learning with R | Class: SDBDIA3A
# Prof: Abdellah TAHIRI, Ph.D
# ============================================================

# 1. Setup ---------------------------------------------------

set.seed(2026)

library(tidymodels)
library(dplyr)
library(ggplot2)
library(tidyr)
library(readr)
library(ranger)
library(kernlab)
library(rpart)
library(xgboost)

source("R/helpers.R")

create_dir("data")
create_dir("models")
create_dir("plots")

# 2. Load and validate data ----------------------------------

if (!file.exists("data/SynthDiabetes2.csv")) {
  source("data/01_load_dataset.R")
}

diabetes <- read.csv(
  "data/SynthDiabetes2.csv",
  stringsAsFactors = FALSE
)

expected_columns <- c(
  "pregnant", "glucose", "pressure", "triceps",
  "insulin", "mass", "pedigree", "age", "diabetes"
)

if (!all(expected_columns %in% names(diabetes))) {
  stop("The dataset does not contain the expected columns.")
}

if (!all(na.omit(unique(diabetes$diabetes)) %in% c("pos", "neg"))) {
  stop("Unexpected target labels. Expected 'pos' and 'neg'.")
}

# Positive class is placed first for yardstick metrics
diabetes <- diabetes %>%
  mutate(
    diabetes = factor(diabetes, levels = c("pos", "neg"))
  )

write_csv(diabetes, "data/SynthDiabetes2_used.csv")

cat("\nDataset dimensions:\n")
print(dim(diabetes))

cat("\nDataset structure:\n")
str(diabetes)

# 3. Data audit ----------------------------------------------

data_audit <- tibble(
  variable = names(diabetes),
  class = sapply(diabetes, function(x) class(x)[1]),
  missing_count = sapply(diabetes, function(x) sum(is.na(x))),
  missing_percentage = round(
    sapply(diabetes, function(x) mean(is.na(x)) * 100),
    2
  )
)

write_csv(data_audit, "models/data_dictionary_audit.csv")

# Descriptive statistics by outcome class
descriptive_summary <- diabetes %>%
  group_by(diabetes) %>%
  summarise(
    across(
      where(is.numeric),
      list(
        mean = ~mean(.x, na.rm = TRUE),
        sd = ~sd(.x, na.rm = TRUE),
        median = ~median(.x, na.rm = TRUE),
        count = ~sum(!is.na(.x))
      ),
      .names = "{.col}_{.fn}"
    ),
    .groups = "drop"
  )

write_csv(
  descriptive_summary,
  "models/descriptive_summary_by_class.csv"
)

# 4. Exploratory Data Analysis -------------------------------

# Outcome distribution
p_outcome <- ggplot(diabetes, aes(x = diabetes, fill = diabetes)) +
  geom_bar(width = 0.6) +
  scale_fill_manual(values = c("pos" = "#c1121f", "neg" = "#2a9d8f")) +
  labs(
    title = "Diabetes Outcome Distribution",
    x = "Diabetes outcome",
    y = "Number of observations"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none")

save_plot(p_outcome, "plots/eda_outcome_distribution.png", width = 7, height = 4.5)

# Missingness by variable
missing_data <- data_audit %>%
  filter(missing_count > 0) %>%
  mutate(variable = reorder(variable, missing_percentage))

p_missing <- ggplot(
  missing_data,
  aes(x = variable, y = missing_percentage)
) +
  geom_col(fill = "#0f4c5c", width = 0.65) +
  coord_flip() +
  labs(
    title = "Missing Values by Variable",
    x = "Variable",
    y = "Missing values (%)"
  ) +
  theme_minimal(base_size = 12)

save_plot(p_missing, "plots/eda_missingness.png", width = 7, height = 4.5)

# Predictor distributions by outcome
diabetes_long <- diabetes %>%
  pivot_longer(
    cols = -diabetes,
    names_to = "predictor",
    values_to = "value"
  )

p_distributions <- ggplot(
  diabetes_long,
  aes(x = diabetes, y = value, fill = diabetes)
) +
  geom_boxplot(na.rm = TRUE, outlier.alpha = 0.5) +
  scale_fill_manual(values = c("pos" = "#c1121f", "neg" = "#2a9d8f")) +
  facet_wrap(~predictor, scales = "free", ncol = 4) +
  labs(
    title = "Predictor Distributions by Diabetes Outcome",
    x = "Diabetes outcome",
    y = "Value"
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "none")

save_plot(
  p_distributions,
  "plots/eda_predictor_distributions.png",
  width = 12,
  height = 6
)

# 5. Stratified train/test split -----------------------------

data_split <- initial_split(
  diabetes,
  prop = 0.80,
  strata = diabetes
)

train_data <- training(data_split)
test_data <- testing(data_split)

cat("\nTraining observations:", nrow(train_data), "\n")
cat("Testing observations:", nrow(test_data), "\n")

# 6. Preprocessing recipe ------------------------------------

diabetes_recipe <- recipe(diabetes ~ ., data = train_data) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

# 7. Stratified five-fold cross-validation -------------------

folds <- vfold_cv(
  train_data,
  v = 5,
  strata = diabetes
)

classification_metrics <- yardstick::metric_set(
  yardstick::roc_auc,
  yardstick::pr_auc,
  yardstick::accuracy,
  yardstick::sens,
  yardstick::spec,
  yardstick::precision,
  yardstick::f_meas
)

control <- control_grid(
  save_pred = TRUE,
  save_workflow = TRUE,
  verbose = TRUE
)

# 8. Define candidate models ---------------------------------

# Baseline models (not tuned)
logistic_model <- logistic_reg() %>%
  set_engine("glm") %>%
  set_mode("classification")

tree_model <- decision_tree(
  cost_complexity = 0.01,
  tree_depth = 10,
  min_n = 5
) %>%
  set_engine("rpart") %>%
  set_mode("classification")

svm_model <- svm_rbf() %>%
  set_engine("kernlab") %>%
  set_mode("classification")

# Tuned models (Random Forest and XGBoost only, per guide)
rf_model <- rand_forest(
  mtry = tune(),
  trees = tune(),
  min_n = tune()
) %>%
  set_engine("ranger", importance = "impurity") %>%
  set_mode("classification")

xgb_model <- boost_tree(
  trees = tune(),
  tree_depth = tune(),
  learn_rate = tune(),
  loss_reduction = 0,
  min_n = tune()
) %>%
  set_engine("xgboost") %>%
  set_mode("classification")

# Create workflows
logistic_workflow <- workflow() %>%
  add_recipe(diabetes_recipe) %>%
  add_model(logistic_model)

tree_workflow <- workflow() %>%
  add_recipe(diabetes_recipe) %>%
  add_model(tree_model)

svm_workflow <- workflow() %>%
  add_recipe(diabetes_recipe) %>%
  add_model(svm_model)

rf_workflow <- workflow() %>%
  add_recipe(diabetes_recipe) %>%
  add_model(rf_model)

xgb_workflow <- workflow() %>%
  add_recipe(diabetes_recipe) %>%
  add_model(xgb_model)

# 9. Model comparison & tuning (training folds only) ---------

cat("\nTraining Logistic Regression...\n")
logistic_results <- fit_resamples(
  logistic_workflow,
  resamples = folds,
  metrics = classification_metrics,
  control = control
)

cat("\nTraining Decision Tree...\n")
tree_results <- fit_resamples(
  tree_workflow,
  resamples = folds,
  metrics = classification_metrics,
  control = control
)

cat("\nTraining SVM-RBF (baseline)...\n")
svm_results <- fit_resamples(
  svm_workflow,
  resamples = folds,
  metrics = classification_metrics,
  control = control
)

cat("\nTraining Random Forest tuning grid...\n")
rf_grid <- grid_regular(
  mtry(range = c(1L, 8L)),
  min_n(range = c(2L, 20L)),
  trees(range = c(300L, 800L)),
  levels = 2
)

rf_results <- tune_grid(
  rf_workflow,
  resamples = folds,
  grid = rf_grid,
  metrics = classification_metrics,
  control = control
)

cat("\nTraining XGBoost tuning grid...\n")
xgb_grid <- grid_regular(
  trees(range = c(200L, 500L)),
  tree_depth(range = c(2L, 6L)),
  learn_rate(range = c(-3, -1)),
  min_n(range = c(2L, 20L)),
  levels = 2
)

xgb_results <- tune_grid(
  xgb_workflow,
  resamples = folds,
  grid = xgb_grid,
  metrics = classification_metrics,
  control = control
)

# 10. Select best tuned RF and XGBoost configurations --------

best_rf <- select_best(rf_results, metric = "roc_auc")
best_xgb <- select_best(xgb_results, metric = "roc_auc")

final_rf_workflow <- finalize_workflow(rf_workflow, best_rf)
final_xgb_workflow <- finalize_workflow(xgb_workflow, best_xgb)

# 11. Collect cross-validation metrics -----------------------

baseline_metrics <- bind_rows(
  collect_metrics(logistic_results) %>%
    mutate(model = "Logistic Regression"),
  collect_metrics(tree_results) %>%
    mutate(model = "Decision Tree"),
  collect_metrics(svm_results) %>%
    mutate(model = "SVM-RBF")
) %>%
  select(model, .metric, mean, std_err)

tuned_metrics <- bind_rows(
  collect_metrics(rf_results) %>%
    filter(.metric == "roc_auc") %>%
    slice_max(mean, n = 1, with_ties = FALSE) %>%
    mutate(model = "Random Forest"),
  collect_metrics(xgb_results) %>%
    filter(.metric == "roc_auc") %>%
    slice_max(mean, n = 1, with_ties = FALSE) %>%
    mutate(model = "XGBoost")
) %>%
  select(model, .metric, mean, std_err)

write_csv(baseline_metrics, "models/cv_model_comparison.csv")
write_csv(tuned_metrics, "models/tuned_cv_metrics.csv")

candidate_ranking <- bind_rows(
  baseline_metrics %>%
    filter(.metric == "roc_auc") %>%
    select(model, mean, std_err),
  tuned_metrics %>%
    select(model, mean, std_err)
) %>%
  rename(
    cv_roc_auc = mean,
    cv_std_err = std_err
  ) %>%
  arrange(desc(cv_roc_auc))

write_csv(candidate_ranking, "models/candidate_ranking.csv")

cat("\nCandidate ranking (5-fold CV ROC-AUC):\n")
print(candidate_ranking)

# 12. Select the best candidate ------------------------------

best_model_name <- candidate_ranking$model[1]
cat("\nSelected model:", best_model_name, "\n")

final_workflow <- switch(
  best_model_name,
  "Logistic Regression" = logistic_workflow,
  "Decision Tree" = tree_workflow,
  "SVM-RBF" = svm_workflow,
  "Random Forest" = final_rf_workflow,
  "XGBoost" = final_xgb_workflow
)

# 12.5. Out-of-fold threshold analysis (training CV only) ----

oof_predictions <- switch(
  best_model_name,
  "Logistic Regression" = collect_predictions(logistic_results),
  "Decision Tree" = collect_predictions(tree_results),
  "SVM-RBF" = collect_predictions(svm_results),
  "Random Forest" = collect_predictions(rf_results) %>%
    filter(.config == best_rf$.config),
  "XGBoost" = collect_predictions(xgb_results) %>%
    filter(.config == best_xgb$.config)
)

thresholds <- seq(0.30, 0.70, by = 0.05)

threshold_results <- purrr::map_dfr(
  thresholds,
  function(thr) {
    pred_class <- factor(
      ifelse(oof_predictions$.pred_pos >= thr, "pos", "neg"),
      levels = c("pos", "neg")
    )

    tibble(
      threshold = thr,
      accuracy = yardstick::accuracy_vec(oof_predictions$diabetes, pred_class),
      sensitivity = yardstick::sens_vec(oof_predictions$diabetes, pred_class, event_level = "first"),
      specificity = yardstick::spec_vec(oof_predictions$diabetes, pred_class, event_level = "first"),
      precision = yardstick::precision_vec(oof_predictions$diabetes, pred_class, event_level = "first"),
      f1_score = yardstick::f_meas_vec(oof_predictions$diabetes, pred_class, event_level = "first")
    )
  }
) %>%
  mutate(youden_j = sensitivity + specificity - 1)

best_threshold <- threshold_results %>%
  slice_max(youden_j, n = 1, with_ties = FALSE) %>%
  pull(threshold)

cat("\nSelected classification threshold (CV Youden's J):", best_threshold, "\n")
print(threshold_results)

saveRDS(best_threshold, "models/best_threshold.rds")
write_csv(threshold_results, "models/threshold_analysis_cv.csv")

# Plot metric evolution across thresholds
threshold_plot_data <- threshold_results %>%
  pivot_longer(
    cols = c(accuracy, sensitivity, specificity, precision, f1_score),
    names_to = "metric",
    values_to = "value"
  )

p_threshold <- ggplot(threshold_plot_data, aes(x = threshold, y = value, color = metric)) +
  geom_line(linewidth = 1) +
  geom_point(size = 2) +
  geom_vline(xintercept = 0.50, linetype = "dotted", color = "#64748b", linewidth = 0.8) +
  geom_vline(xintercept = best_threshold, linetype = "dashed", color = "#0f172a", linewidth = 0.9) +
  annotate(
    "text", x = best_threshold, y = 0.08,
    label = sprintf("Optimal = %.2f", best_threshold),
    hjust = -0.1, size = 3.4, color = "#0f172a", fontface = "bold"
  ) +
  scale_x_continuous(breaks = thresholds) +
  scale_y_continuous(limits = c(0, 1)) +
  labs(
    title = paste("Performance by Threshold (CV OOF) -", best_model_name),
    subtitle = "Dashed line: Youden's J optimal threshold | Dotted line: 0.50 reference",
    x = "Classification threshold",
    y = "Metric value",
    color = "Metric"
  ) +
  theme_minimal(base_size = 12)

save_plot(p_threshold, "plots/threshold_performance.png", width = 8, height = 5)

# 13. Final training and held-out test evaluation ------------

classification_threshold <- best_threshold

final_fit <- last_fit(
  final_workflow,
  split = data_split,
  metrics = classification_metrics
)

final_workflow_fit <- extract_workflow(final_fit)

# Save fitted workflow for Shiny
saveRDS(final_workflow_fit, "models/final_workflow.rds")

# Predictions on held-out test data using the CV-selected threshold
test_predictions <- collect_predictions(final_fit) %>%
  mutate(
    .predicted_class = factor(
      if_else(.pred_pos >= classification_threshold, "pos", "neg"),
      levels = c("pos", "neg")
    )
  )

# 14. Test metrics (selected threshold + 0.50 reference) -----

test_metrics_base <- collect_metrics(final_fit) %>%
  filter(.metric %in% c("roc_auc", "pr_auc")) %>%
  select(.metric, .estimate) %>%
  pivot_wider(names_from = .metric, values_from = .estimate)

brier_score <- mean(
  (test_predictions$.pred_pos - as.numeric(test_predictions$diabetes == "pos"))^2
)

compute_test_metrics_at <- function(thr) {
  pred_cls <- factor(
    if_else(test_predictions$.pred_pos >= thr, "pos", "neg"),
    levels = c("pos", "neg")
  )
  bind_cols(
    test_metrics_base,
    tibble(
      accuracy = yardstick::accuracy_vec(test_predictions$diabetes, pred_cls),
      sensitivity = yardstick::sens_vec(test_predictions$diabetes, pred_cls, event_level = "first"),
      specificity = yardstick::spec_vec(test_predictions$diabetes, pred_cls, event_level = "first"),
      precision = yardstick::precision_vec(test_predictions$diabetes, pred_cls, event_level = "first"),
      f1_score = yardstick::f_meas_vec(test_predictions$diabetes, pred_cls, event_level = "first")
    )
  ) %>%
    mutate(
      brier_score = brier_score,
      classification_threshold = thr
    )
}

test_metrics <- compute_test_metrics_at(classification_threshold)
test_metrics_050 <- compute_test_metrics_at(0.50)

write_csv(test_metrics, "models/test_metrics.csv")
write_csv(test_metrics_050, "models/test_metrics_050.csv")

# Confusion matrix
confusion <- conf_mat(
  test_predictions,
  truth = diabetes,
  estimate = .predicted_class
)

write_csv(as.data.frame(confusion$table), "models/confusion_matrix.csv")

# Save test predictions
write_csv(test_predictions, "models/test_predictions.csv")

# 15. ROC curve ----------------------------------------------

roc_data <- roc_curve(
  test_predictions,
  truth = diabetes,
  .pred_pos,
  event_level = "first"
)

p_roc <- autoplot(roc_data) +
  labs(
    title = paste("ROC Curve -", best_model_name),
    x = "False Positive Rate",
    y = "True Positive Rate"
  ) +
  theme_minimal(base_size = 12)

save_plot(p_roc, "plots/test_roc_curve.png", width = 7, height = 5)

# 16. Save session information -------------------------------

capture.output(
  sessionInfo(),
  file = "models/sessionInfo.txt"
)

cat("\n========================================\n")
cat("TRAINING PIPELINE COMPLETED\n")
cat("Selected model:", best_model_name, "\n")
cat("Classification threshold:", classification_threshold, "\n")
cat("========================================\n")
print(test_metrics)
