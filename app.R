# ============================================================
# DIABETES CLASSIFICATION WITH R AND SHINY
# Interactive Shiny Application
# Course: Machine Learning with R | Class: SDBDIA3A
# Prof: Abdellah TAHIRI, Ph.D
# ============================================================

library(shiny)
library(bslib)
library(DT)
library(dplyr)
library(tidyr)
library(ggplot2)
library(readr)
library(scales)
library(tidymodels)
library(ranger)
library(kernlab)
library(rpart)
library(xgboost)

# ---- Load saved artifacts safely ---------------------------

MODEL_PATH <- "models/final_workflow.rds"
THRESHOLD_PATH <- "models/best_threshold.rds"

read_csv_safe <- function(path) {
  if (file.exists(path)) readr::read_csv(path, show_col_types = FALSE) else NULL
}

find_plot_path <- function(filename) {
  candidates <- c(file.path("plots", filename), file.path("models", filename))
  existing <- candidates[file.exists(candidates)]
  if (length(existing) > 0) existing[[1]] else NULL
}

artifact_missing <- !file.exists(MODEL_PATH)
final_workflow_fit <- if (!artifact_missing) readRDS(MODEL_PATH) else NULL
saved_threshold <- if (file.exists(THRESHOLD_PATH)) {
  as.numeric(readRDS(THRESHOLD_PATH))
} else {
  0.50
}

candidate_ranking   <- read_csv_safe("models/candidate_ranking.csv")
cv_comparison       <- read_csv_safe("models/cv_model_comparison.csv")
test_metrics_df     <- read_csv_safe("models/test_metrics.csv")
test_predictions_df <- read_csv_safe("models/test_predictions.csv")
threshold_cv_df     <- read_csv_safe("models/threshold_analysis_cv.csv")
data_audit_df       <- read_csv_safe("models/data_dictionary_audit.csv")
desc_summary_df     <- read_csv_safe("models/descriptive_summary_by_class.csv")
dataset_used_df     <- read_csv_safe("data/SynthDiabetes2_used.csv")

session_info_text <- if (file.exists("models/sessionInfo.txt")) {
  paste(readLines("models/sessionInfo.txt", warn = FALSE), collapse = "\n")
} else {
  "models/sessionInfo.txt not found. Run source('train_model.R') to generate it."
}

selected_model_name <- if (!is.null(candidate_ranking) && nrow(candidate_ranking) > 0) {
  candidate_ranking$model[1]
} else {
  "Selected Model"
}

if (!is.null(test_predictions_df) && "diabetes" %in% names(test_predictions_df)) {
  test_predictions_df <- test_predictions_df %>%
    mutate(diabetes = factor(diabetes, levels = c("pos", "neg")))
}

# ---- Metadata & helpers ------------------------------------

predictor_cols <- c(
  "pregnant", "glucose", "pressure", "triceps",
  "insulin", "mass", "pedigree", "age"
)

predictor_labels <- c(
  pregnant = "Pregnancies",
  glucose  = "Glucose (mg/dL)",
  pressure = "Blood Pressure (mm Hg)",
  triceps  = "Triceps Skinfold (mm)",
  insulin  = "2-Hour Insulin (mu U/mL)",
  mass     = "BMI (kg/m²)",
  pedigree = "Pedigree Function",
  age      = "Age (years)"
)

get_stat <- function(col, fn, fallback) {
  if (!is.null(dataset_used_df) && col %in% names(dataset_used_df)) {
    val <- fn(dataset_used_df[[col]], na.rm = TRUE)
    if (is.finite(val)) return(val)
  }
  fallback
}

class_medians_tbl <- if (!is.null(dataset_used_df) && "diabetes" %in% names(dataset_used_df)) {
  dataset_used_df %>%
    group_by(diabetes) %>%
    summarise(
      across(all_of(predictor_cols), ~ round(median(.x, na.rm = TRUE), 3)),
      .groups = "drop"
    ) %>%
    pivot_longer(cols = -diabetes, names_to = "variable", values_to = "median_val") %>%
    pivot_wider(names_from = diabetes, values_from = median_val, names_prefix = "median_")
} else {
  NULL
}

# Extract variable importance for ranger engine
importance_df <- tryCatch({
  if (!is.null(final_workflow_fit)) {
    fit_obj <- workflows::extract_fit_engine(final_workflow_fit)
    if (inherits(fit_obj, "ranger") && !is.null(fit_obj$variable.importance)) {
      tibble::tibble(
        variable = names(fit_obj$variable.importance),
        importance = as.numeric(fit_obj$variable.importance)
      ) %>%
        mutate(
          label = unname(predictor_labels[variable]),
          label = ifelse(is.na(label), variable, label)
        ) %>%
        arrange(desc(importance))
    } else {
      NULL
    }
  } else {
    NULL
  }
}, error = function(e) NULL)

# Extract hyperparameters summary
hyperparams_text <- tryCatch({
  if (!is.null(final_workflow_fit)) {
    spec <- workflows::extract_spec_parsnip(final_workflow_fit)
    args <- spec$args
    non_null <- Filter(function(x) !is.null(rlang::eval_tidy(x)), args)
    if (length(non_null) > 0) {
      paste(
        names(non_null),
        vapply(non_null, function(x) as.character(rlang::eval_tidy(x)), character(1)),
        sep = " = ",
        collapse = "  |  "
      )
    } else {
      "Default parameters"
    }
  } else {
    "N/A"
  }
}, error = function(e) "Unavailable")

compute_metrics_at_threshold <- function(df, thr) {
  pred_class <- factor(ifelse(df$.pred_pos >= thr, "pos", "neg"), levels = c("pos", "neg"))
  truth <- factor(df$diabetes, levels = c("pos", "neg"))

  tibble::tibble(
    roc_auc     = yardstick::roc_auc_vec(truth, df$.pred_pos, event_level = "first"),
    pr_auc      = yardstick::pr_auc_vec(truth, df$.pred_pos, event_level = "first"),
    accuracy    = yardstick::accuracy_vec(truth, pred_class),
    sensitivity = yardstick::sens_vec(truth, pred_class, event_level = "first"),
    specificity = yardstick::spec_vec(truth, pred_class, event_level = "first"),
    precision   = yardstick::precision_vec(truth, pred_class, event_level = "first"),
    f1_score    = yardstick::f_meas_vec(truth, pred_class, event_level = "first"),
    brier_score = mean((df$.pred_pos - as.numeric(truth == "pos"))^2)
  )
}

fmt_metric <- function(x) {
  if (is.null(x) || length(x) == 0 || is.na(x)) "—" else sprintf("%.3f", x)
}

# ---- Clean Modern Theme ------------------------------------

app_theme <- bs_theme(
  version = 5,
  preset = "shiny",
  bg = "#f5f7fa",
  fg = "#1e293b",
  primary = "#0f4c5c",
  secondary = "#475569",
  success = "#15803d",
  danger = "#b91c1c",
  warning = "#b45309",
  base_font = font_google("Inter"),
  heading_font = font_google("Plus Jakarta Sans"),
  "navbar-bg" = "#0f4c5c",
  "border-radius" = "0.6rem"
)

# ---- UI ----------------------------------------------------

ui <- page_navbar(
  id = "main_nav",
  title = tags$span(
    "Diabetes Classification",
    tags$span(" · R & Shiny", style = "font-weight: 400; opacity: 0.78; font-size: 0.92em;")
  ),
  theme = app_theme,
  fillable = FALSE,
  header = tagList(
    tags$style(HTML("
      body {
        background-color: #f5f7fa;
      }
      .navbar-brand, .navbar .nav-link {
        color: #ffffff !important;
      }
      .navbar .nav-link {
        color: rgba(255, 255, 255, 0.82) !important;
        padding: 0.55rem 0.95rem !important;
        transition: color 0.15s ease;
      }
      .navbar .nav-link:hover {
        color: #ffffff !important;
      }
      .navbar .nav-link.active {
        color: #ffffff !important;
        font-weight: 600;
        border-bottom: 2px solid #5eead4;
      }
      .navbar-badge {
        background: rgba(255, 255, 255, 0.14);
        color: #e2f1f2;
        font-size: 0.78rem;
        font-weight: 500;
        padding: 4px 10px;
        border-radius: 999px;
        border: 1px solid rgba(255, 255, 255, 0.22);
      }
      .page-wrap {
        max-width: 1320px;
        margin: 0 auto;
        padding: 0 12px 28px 12px;
      }
      .disclaimer-bar {
        max-width: 1320px;
        margin: 12px auto 12px auto;
        padding: 9px 15px;
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 4px solid #d97706;
        border-radius: 8px;
        color: #78350f;
        font-size: 0.84rem;
        line-height: 1.45;
      }
      .disclaimer-bar code {
        background: rgba(217, 119, 6, 0.12);
        color: #78350f;
        padding: 1px 5px;
        border-radius: 4px;
        font-size: 0.82em;
      }
      .card {
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
        margin-bottom: 16px;
        background: #ffffff;
        border-radius: 10px;
        overflow: hidden;
      }
      .card-header {
        background-color: #ffffff;
        border-bottom: 1px solid #f1f5f9;
        font-weight: 600;
        color: #0f172a;
        font-size: 0.94rem;
        padding: 11px 18px;
      }
      .form-label, .control-label {
        font-size: 0.84rem;
        font-weight: 500;
        color: #334155;
        margin-bottom: 4px;
      }
      .form-group {
        margin-bottom: 10px;
      }
      .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 15px 18px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
        height: 100%;
      }
      .kpi-card.accent-primary { box-shadow: inset 0 3px 0 0 #0f4c5c, 0 1px 4px rgba(15, 23, 42, 0.05); }
      .kpi-card.accent-success { box-shadow: inset 0 3px 0 0 #15803d, 0 1px 4px rgba(15, 23, 42, 0.05); }
      .kpi-card.accent-danger  { box-shadow: inset 0 3px 0 0 #b91c1c, 0 1px 4px rgba(15, 23, 42, 0.05); }
      .kpi-card.accent-slate   { box-shadow: inset 0 3px 0 0 #64748b, 0 1px 4px rgba(15, 23, 42, 0.05); }
      .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin-bottom: 5px;
        font-weight: 600;
      }
      .kpi-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.2;
      }
      .kpi-value.val-success { color: #15803d; }
      .kpi-value.val-danger  { color: #b91c1c; }
      .kpi-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-top: 5px;
      }
      .helper-text {
        font-size: 0.82rem;
        color: #64748b;
      }
      .eda-img-wrap {
        width: 100%;
        text-align: center;
        padding: 8px 4px;
      }
      .eda-img-wrap img {
        max-width: 100%;
        height: auto !important;
        max-height: 460px;
        object-fit: contain;
        display: inline-block;
        border-radius: 4px;
      }
      .eda-img-wide img {
        max-height: 540px;
      }
      .missing-artifact {
        max-width: 1320px;
        margin: 12px auto;
        padding: 18px 22px;
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 4px solid #b91c1c;
        border-radius: 6px;
        color: #7f1d1d;
      }
      .info-list {
        list-style: none;
        padding-left: 0;
        margin-bottom: 0;
      }
      .info-list li {
        padding: 7px 0;
        border-bottom: 1px solid #f1f5f9;
        font-size: 0.9rem;
      }
      .info-list li:last-child { border-bottom: none; }
      .session-pre {
        max-height: 320px;
        overflow-y: auto;
        font-size: 0.78rem;
        background: #f8fafc;
        padding: 12px;
        border: 1px solid #e2e8f0;
        border-radius: 6px;
        margin-bottom: 0;
      }
      .bslib-sidebar-layout > .sidebar {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
      }
      .app-footer {
        max-width: 1320px;
        margin: 0 auto;
        padding: 8px 12px 24px 12px;
        font-size: 0.8rem;
        color: #64748b;
        text-align: center;
      }
    ")),
    div(
      class = "px-3",
      div(
        class = "disclaimer-bar",
        tags$strong("Educational use only: "),
        "This app uses the synthetic dataset ",
        tags$code("mlbench::SynthDiabetes2"),
        " and is ",
        tags$strong("not a medical device"),
        ". Do not use it to diagnose, screen, or treat anyone."
      ),
      if (artifact_missing) {
        div(
          class = "missing-artifact",
          tags$h5(class = "mb-1", tags$strong("Model artifact missing")),
          tags$p(
            class = "mb-0",
            "Run ", tags$code('source("train_model.R")'),
            " from the project root directory to generate ",
            tags$code("models/final_workflow.rds"), " before launching Shiny."
          )
        )
      }
    )
  ),

  # ==================== TAB 1: PREDICTION ===================
  nav_panel(
    title = "Prediction",
    div(
      class = "page-wrap",
      layout_columns(
        col_widths = c(4, 8),

        # Left input card
        card(
          card_header("Input Predictors"),
          card_body(
            p(
              class = "helper-text mb-3",
              "Enter values for the eight predictors. Defaults are dataset medians. ",
              "Optional blank fields are imputed by the trained pipeline."
            ),
            layout_columns(
              col_widths = c(6, 6),
              numericInput("pregnant", "Pregnancies", value = round(get_stat("pregnant", median, 3)), min = 0, max = 20, step = 1),
              numericInput("age", "Age (years)", value = round(get_stat("age", median, 28)), min = 18, max = 100, step = 1)
            ),
            layout_columns(
              col_widths = c(6, 6),
              numericInput("glucose", "Glucose (mg/dL)", value = round(get_stat("glucose", median, 119)), min = 40, max = 250, step = 1),
              numericInput("pressure", "Blood Pressure (mm Hg)", value = round(get_stat("pressure", median, 72)), min = 20, max = 140, step = 1)
            ),
            layout_columns(
              col_widths = c(6, 6),
              numericInput("triceps", "Triceps (mm)", value = round(get_stat("triceps", median, 30)), min = 5, max = 80, step = 1),
              numericInput("insulin", "Insulin (mu U/mL)", value = round(get_stat("insulin", median, 125)), min = 10, max = 900, step = 1)
            ),
            layout_columns(
              col_widths = c(6, 6),
              numericInput("mass", "BMI (kg/m²)", value = round(get_stat("mass", median, 32.8), 1), min = 12, max = 70, step = 0.1),
              numericInput("pedigree", "Pedigree", value = round(get_stat("pedigree", median, 0.367), 3), min = 0.05, max = 3.0, step = 0.01)
            ),
            hr(class = "my-2"),
            sliderInput(
              "pred_threshold",
              "Illustrative classification threshold",
              min = 0.10, max = 0.90, value = saved_threshold, step = 0.01
            ),
            p(
              class = "helper-text mb-2",
              "Reference: 0.50 | CV Youden optimal: ",
              tags$strong(sprintf("%.2f", saved_threshold)),
              " (not a clinical cut-off)."
            ),
            div(
              class = "d-flex gap-2 mb-3",
              actionButton("pred_thr_050", "0.50 (Ref.)", class = "btn-outline-secondary btn-sm flex-fill"),
              actionButton("pred_thr_opt", paste0(sprintf("%.2f", saved_threshold), " (CV Opt)"), class = "btn-outline-primary btn-sm flex-fill")
            ),
            actionButton(
              "run_pred",
              "Run prediction",
              class = "btn-primary w-100 mb-2",
              disabled = if (artifact_missing) NA else NULL
            ),
            div(
              class = "d-flex justify-content-between gap-2",
              actionButton("preset_low", "Low example", class = "btn-outline-secondary btn-sm flex-fill"),
              actionButton("preset_high", "High example", class = "btn-outline-secondary btn-sm flex-fill"),
              actionButton("reset_inputs", "Reset", class = "btn-outline-secondary btn-sm flex-fill")
            )
          )
        ),

        # Right results column
        div(
          uiOutput("prediction_kpis"),
          card(
            class = "mt-3",
            card_header(paste("Predicted Probability vs. Threshold —", selected_model_name)),
            card_body(
              plotOutput("pred_prob_plot", height = "230px"),
              p(
                class = "helper-text mb-0 mt-2",
                "Changing the threshold updates the predicted class immediately without refitting the model."
              )
            )
          ),
          card(
            card_header("Entered Values vs. Class Medians"),
            card_body(
              class = "p-2",
              DTOutput("input_comparison_table")
            )
          )
        )
      )
    )
  ),

  # ==================== TAB 2: EVALUATION ===================
  nav_panel(
    title = "Evaluation",
    div(
      class = "page-wrap",

      # Threshold bar
      card(
        card_body(
          class = "py-3",
          layout_columns(
            col_widths = c(6, 3, 3),
            sliderInput(
              "eval_threshold",
              "Interactive test threshold (held-out test set)",
              min = 0.10, max = 0.90, value = saved_threshold, step = 0.01
            ),
            div(
              class = "pt-4 d-flex gap-2",
              actionButton("eval_reset_050", "0.50 (Ref.)", class = "btn-outline-secondary btn-sm"),
              actionButton("eval_set_opt", paste0(sprintf("%.2f", saved_threshold), " (CV Opt)"), class = "btn-outline-primary btn-sm")
            ),
            div(
              class = "pt-3 helper-text",
              "Model: ", tags$strong(selected_model_name), tags$br(),
              "Test partition: ",
              tags$strong(if (!is.null(test_predictions_df)) nrow(test_predictions_df) else "—"),
              " observations (20% stratified)."
            )
          )
        )
      ),

      # 8 Evaluation Metrics
      uiOutput("eval_kpis"),

      # ROC Curve & Confusion Matrix (Model Evaluation plots belong here!)
      layout_columns(
        col_widths = c(6, 6),
        class = "mt-3",
        card(
          card_header(paste("ROC Curve (Held-out Test Set) —", selected_model_name)),
          card_body(plotOutput("eval_roc_plot", height = "320px"))
        ),
        card(
          card_header("Confusion Matrix (at Selected Threshold)"),
          card_body(plotOutput("eval_cm_plot", height = "320px"))
        )
      ),

      # Model Comparison (5-fold CV)
      layout_columns(
        col_widths = c(6, 6),
        card(
          card_header("5-Fold Stratified CV ROC-AUC Comparison"),
          card_body(plotOutput("cv_ranking_plot", height = "290px"))
        ),
        card(
          card_header("Candidate Model Ranking"),
          card_body(
            class = "p-3",
            DTOutput("candidate_ranking_table"),
            p(
              class = "helper-text mb-0 mt-3",
              "Random Forest and XGBoost are tuned using training folds only. ",
              "Logistic Regression, Decision Tree, and SVM-RBF are baseline models. ",
              "The winner is selected by highest mean CV ROC-AUC."
            )
          )
        )
      ),

      # CV Threshold Analysis (OOF)
      card(
        card_header("Threshold Effect Analysis (5-Fold CV Out-of-Fold)"),
        card_body(
          plotOutput("threshold_cv_plot", height = "290px"),
          p(
            class = "helper-text mb-0 mt-2",
            "Dashed line: Youden's J optimal threshold (",
            tags$strong(sprintf("%.2f", saved_threshold)),
            ") selected on CV training folds only. Dotted line: 0.50 reference threshold."
          )
        )
      ),

      # Held-out test predictions
      card(
        card_header(
          div(
            class = "d-flex justify-content-between align-items-center",
            tags$span("Held-out Test Predictions"),
            downloadButton("download_test_preds", "Download CSV", class = "btn-outline-primary btn-sm")
          )
        ),
        card_body(
          class = "p-3",
          DTOutput("test_predictions_table")
        )
      )
    )
  ),

  # ==================== TAB 3: MODEL & DATA =================
  nav_panel(
    title = "Model & Data",
    div(
      class = "page-wrap",

      # Selected Model + Variable Importance
      layout_columns(
        col_widths = c(6, 6),
        card(
          card_header("Selected Model & Methodology"),
          card_body(
            tags$ul(
              class = "info-list",
              tags$li(tags$strong("Selected model: "), selected_model_name),
              tags$li(tags$strong("Hyperparameters: "), tags$code(hyperparams_text)),
              tags$li(tags$strong("Split strategy: "), "80% train / 20% test (stratified on ", tags$code("diabetes"), ")"),
              tags$li(tags$strong("Resampling: "), "5-fold stratified cross-validation (training data only)"),
              tags$li(tags$strong("Preprocessing: "), "median imputation → zero-variance removal → normalization"),
              tags$li(tags$strong("Selection metric: "), "mean CV ROC-AUC (test set kept untouched)"),
              tags$li(tags$strong("Classification threshold: "), sprintf("%.2f (CV Youden's J) · ref. 0.50", saved_threshold)),
              tags$li(tags$strong("Random seed: "), tags$code("2026"))
            )
          )
        ),
        card(
          card_header("Variable Importance (Fitted Model)"),
          card_body(plotOutput("vip_plot", height = "290px"))
        )
      ),

      # Clean EDA Card (sub-tabs so every plot renders full-size with zero clipping!)
      navset_card_tab(
        title = "Exploratory Data Analysis (EDA)",
        nav_panel(
          "Outcome & Missingness",
          layout_columns(
            col_widths = c(6, 6),
            div(
              class = "eda-img-wrap",
              imageOutput("eda_outcome_img", height = "auto")
            ),
            div(
              class = "eda-img-wrap",
              imageOutput("eda_missing_img", height = "auto")
            )
          )
        ),
        nav_panel(
          "Predictor Distributions",
          div(
            class = "eda-img-wrap eda-img-wide",
            imageOutput("eda_predictors_img", height = "auto")
          )
        )
      ),

      # Data Audit + Provenance & Limitations
      layout_columns(
        col_widths = c(5, 7),
        card(
          card_header("Data Dictionary & Missingness Audit"),
          card_body(
            class = "p-2",
            DTOutput("data_audit_table")
          )
        ),
        card(
          card_header("Dataset Provenance & Limitations"),
          card_body(
            tags$p(
              tags$strong("Source: "), tags$code("mlbench::SynthDiabetes2"),
              " — 768 synthetic observations and 9 variables (8 predictors + target ",
              tags$code("diabetes"), " with levels ", tags$code("pos"), " / ", tags$code("neg"), ")."
            ),
            tags$p(
              "Designed to mimic the structure and missingness pattern of the historic Pima dataset, ",
              "which was removed from ", tags$code("mlbench"),
              " due to provenance and consent concerns. No row corresponds to a real person."
            ),
            tags$p(
              class = "mb-0",
              tags$strong("Limitations: "),
              "Strictly an educational demonstration. No external, prospective, or clinical validation ",
              "or fairness auditing has been performed. Model probabilities are not medical risk estimates."
            )
          )
        )
      ),

      # Descriptive summary
      card(
        card_header("Descriptive Statistics by Outcome Class"),
        card_body(
          class = "p-2",
          DTOutput("desc_summary_table")
        )
      ),

      # Session info
      accordion(
        open = FALSE,
        accordion_panel(
          "R Session Information (models/sessionInfo.txt)",
          tags$pre(class = "session-pre", session_info_text)
        )
      )
    )
  ),

  footer = div(
    class = "app-footer",
    "Course: Machine Learning with R (SDBDIA3A) · Prof. Abdellah TAHIRI, Ph.D · Synthetic data educational demo"
  )
)

# ---- Server ------------------------------------------------

server <- function(input, output, session) {

  # Threshold preset buttons
  observeEvent(input$pred_thr_050, {
    updateSliderInput(session, "pred_threshold", value = 0.50)
  })
  observeEvent(input$pred_thr_opt, {
    updateSliderInput(session, "pred_threshold", value = round(saved_threshold, 2))
  })
  observeEvent(input$eval_reset_050, {
    updateSliderInput(session, "eval_threshold", value = 0.50)
  })
  observeEvent(input$eval_set_opt, {
    updateSliderInput(session, "eval_threshold", value = round(saved_threshold, 2))
  })

  # Example profile buttons
  observeEvent(input$preset_low, {
    updateNumericInput(session, "pregnant", value = 1)
    updateNumericInput(session, "glucose", value = 92)
    updateNumericInput(session, "pressure", value = 66)
    updateNumericInput(session, "triceps", value = 21)
    updateNumericInput(session, "insulin", value = 75)
    updateNumericInput(session, "mass", value = 24.5)
    updateNumericInput(session, "pedigree", value = 0.22)
    updateNumericInput(session, "age", value = 24)
  })

  observeEvent(input$preset_high, {
    updateNumericInput(session, "pregnant", value = 7)
    updateNumericInput(session, "glucose", value = 168)
    updateNumericInput(session, "pressure", value = 82)
    updateNumericInput(session, "triceps", value = 36)
    updateNumericInput(session, "insulin", value = 240)
    updateNumericInput(session, "mass", value = 38.5)
    updateNumericInput(session, "pedigree", value = 0.78)
    updateNumericInput(session, "age", value = 48)
  })

  observeEvent(input$reset_inputs, {
    updateNumericInput(session, "pregnant", value = round(get_stat("pregnant", median, 3)))
    updateNumericInput(session, "glucose", value = round(get_stat("glucose", median, 119)))
    updateNumericInput(session, "pressure", value = round(get_stat("pressure", median, 72)))
    updateNumericInput(session, "triceps", value = round(get_stat("triceps", median, 30)))
    updateNumericInput(session, "insulin", value = round(get_stat("insulin", median, 125)))
    updateNumericInput(session, "mass", value = round(get_stat("mass", median, 32.8), 1))
    updateNumericInput(session, "pedigree", value = round(get_stat("pedigree", median, 0.367), 3))
    updateNumericInput(session, "age", value = round(get_stat("age", median, 28)))
    updateSliderInput(session, "pred_threshold", value = 0.50)
  })

  # Prediction triggered on button click (and once on load)
  new_patient_df <- eventReactive(input$run_pred, {
    tibble::tibble(
      pregnant = as.numeric(input$pregnant),
      glucose  = as.numeric(input$glucose),
      pressure = as.numeric(input$pressure),
      triceps  = as.numeric(input$triceps),
      insulin  = as.numeric(input$insulin),
      mass     = as.numeric(input$mass),
      pedigree = as.numeric(input$pedigree),
      age      = as.numeric(input$age)
    )
  }, ignoreNULL = FALSE)

  pred_probs <- reactive({
    req(!artifact_missing, !is.null(final_workflow_fit))
    probs <- predict(final_workflow_fit, new_data = new_patient_df(), type = "prob")
    list(
      pos = as.numeric(probs$.pred_pos[1]),
      neg = as.numeric(probs$.pred_neg[1])
    )
  })

  kpi_box <- function(label, value, sub = NULL, accent = "accent-primary", val_class = NULL) {
    div(
      class = paste("kpi-card", accent),
      div(class = "kpi-label", label),
      div(class = paste("kpi-value", val_class), value),
      if (!is.null(sub)) div(class = "kpi-sub", sub)
    )
  }

  output$prediction_kpis <- renderUI({
    if (artifact_missing) return(NULL)
    p <- pred_probs()
    thr <- input$pred_threshold
    is_pos <- p$pos >= thr

    layout_columns(
      col_widths = c(4, 4, 4),
      kpi_box(
        "Predicted Class",
        if (is_pos) "Positive" else "Negative",
        paste0("Threshold: ", sprintf("%.2f", thr)),
        accent = if (is_pos) "accent-danger" else "accent-success",
        val_class = if (is_pos) "val-danger" else "val-success"
      ),
      kpi_box(
        "P(diabetes = pos)",
        scales::percent(p$pos, accuracy = 0.1),
        "Model probability score",
        accent = "accent-primary"
      ),
      kpi_box(
        "P(diabetes = neg)",
        scales::percent(p$neg, accuracy = 0.1),
        "Complement probability",
        accent = "accent-slate"
      )
    )
  })

  output$pred_prob_plot <- renderPlot({
    req(!artifact_missing)
    p <- pred_probs()
    thr <- input$pred_threshold

    plot_df <- tibble::tibble(
      class = factor(c("Positive (pos)", "Negative (neg)"),
                     levels = c("Negative (neg)", "Positive (pos)")),
      prob = c(p$pos, p$neg)
    )

    ggplot(plot_df, aes(x = prob, y = class, fill = class)) +
      geom_col(width = 0.52) +
      geom_vline(xintercept = thr, linetype = "dashed", color = "#0f172a", linewidth = 0.9) +
      annotate(
        "label", x = thr, y = 2.52,
        label = sprintf("Threshold %.2f", thr),
        hjust = if (thr > 0.78) 1.05 else -0.05,
        size = 3.3, color = "#0f172a", fill = "#f1f5f9",
        label.size = 0.2, fontface = "bold"
      ) +
      geom_text(
        aes(label = scales::percent(prob, accuracy = 0.1)),
        hjust = ifelse(plot_df$prob > 0.18, 1.16, -0.16),
        color = ifelse(plot_df$prob > 0.18, "white", "#0f172a"),
        fontface = "bold", size = 4
      ) +
      scale_x_continuous(
        limits = c(0, 1),
        breaks = seq(0, 1, by = 0.25),
        labels = scales::percent_format()
      ) +
      scale_y_discrete(expand = expansion(add = c(0.45, 0.72))) +
      scale_fill_manual(values = c("Negative (neg)" = "#0f766e", "Positive (pos)" = "#c0392b")) +
      labs(x = "Predicted probability", y = NULL) +
      theme_minimal(base_size = 12) +
      theme(
        legend.position = "none",
        panel.grid.minor = element_blank(),
        panel.grid.major.y = element_blank(),
        axis.text.y = element_text(face = "bold", color = "#0f172a", size = 11),
        axis.title.x = element_text(margin = margin(t = 8), color = "#475569"),
        plot.margin = margin(t = 12, r = 16, b = 8, l = 6)
      )
  })

  output$input_comparison_table <- renderDT({
    req(!artifact_missing)
    pat <- new_patient_df()
    tbl <- tibble::tibble(
      variable = predictor_cols,
      Predictor = unname(predictor_labels[predictor_cols]),
      Entered = as.numeric(pat[1, predictor_cols])
    )
    if (!is.null(class_medians_tbl)) {
      tbl <- tbl %>%
        left_join(class_medians_tbl, by = "variable") %>%
        select(Predictor, Entered, `Neg Median` = median_neg, `Pos Median` = median_pos)
    } else {
      tbl <- tbl %>% select(Predictor, Entered)
    }
    datatable(
      tbl,
      rownames = FALSE,
      options = list(dom = "t", pageLength = 8, ordering = FALSE)
    ) %>%
      formatRound(columns = setdiff(names(tbl), "Predictor"), digits = 2)
  })

  # ==================== EVALUATION TAB ======================

  eval_metrics <- reactive({
    req(!is.null(test_predictions_df))
    compute_metrics_at_threshold(test_predictions_df, input$eval_threshold)
  })

  output$eval_kpis <- renderUI({
    req(!is.null(test_predictions_df))
    m <- eval_metrics()
    tagList(
      layout_columns(
        col_widths = c(3, 3, 3, 3),
        kpi_box("ROC-AUC", fmt_metric(m$roc_auc), "Threshold-independent", "accent-primary"),
        kpi_box("PR-AUC", fmt_metric(m$pr_auc), "Threshold-independent", "accent-primary"),
        kpi_box("Brier Score", fmt_metric(m$brier_score), "Lower is better", "accent-slate"),
        kpi_box("Accuracy", fmt_metric(m$accuracy), sprintf("At threshold %.2f", input$eval_threshold), "accent-success")
      ),
      div(class = "mt-3",
        layout_columns(
          col_widths = c(3, 3, 3, 3),
          kpi_box("Sensitivity / Recall", fmt_metric(m$sensitivity), "True positive rate", "accent-slate"),
          kpi_box("Specificity", fmt_metric(m$specificity), "True negative rate", "accent-slate"),
          kpi_box("Precision", fmt_metric(m$precision), "Positive predictive value", "accent-slate"),
          kpi_box("F1 Score", fmt_metric(m$f1_score), "Harmonic mean of P & R", "accent-slate")
        )
      )
    )
  })

  output$eval_roc_plot <- renderPlot({
    req(!is.null(test_predictions_df))
    m <- eval_metrics()
    roc_df <- yardstick::roc_curve(
      test_predictions_df,
      truth = diabetes,
      .pred_pos,
      event_level = "first"
    )
    active_pt <- tibble::tibble(fpr = 1 - m$specificity, tpr = m$sensitivity)

    ggplot(roc_df, aes(x = 1 - specificity, y = sensitivity)) +
      geom_abline(lty = 2, color = "#94a3b8") +
      geom_path(color = "#0f4c5c", linewidth = 1.2) +
      geom_point(data = active_pt, aes(x = fpr, y = tpr), color = "#c1121f", size = 4) +
      annotate(
        "text", x = 0.56, y = 0.14,
        label = sprintf("AUC = %.3f\nThreshold = %.2f", m$roc_auc, input$eval_threshold),
        size = 3.8, hjust = 0, color = "#0f172a"
      ) +
      coord_equal() +
      labs(
        x = "False Positive Rate (1 - Specificity)",
        y = "True Positive Rate (Sensitivity)"
      ) +
      theme_minimal(base_size = 12)
  })

  output$eval_cm_plot <- renderPlot({
    req(!is.null(test_predictions_df))
    thr <- input$eval_threshold
    cm_data <- test_predictions_df %>%
      mutate(
        pred_class = factor(ifelse(.pred_pos >= thr, "pos", "neg"), levels = c("pos", "neg")),
        truth = factor(diabetes, levels = c("pos", "neg"))
      ) %>%
      count(pred_class, truth, .drop = FALSE) %>%
      mutate(
        pct = n / sum(n),
        label = sprintf("%d\n(%.1f%%)", n, pct * 100)
      )

    ggplot(cm_data, aes(x = truth, y = pred_class, fill = n)) +
      geom_tile(color = "white", linewidth = 2) +
      geom_text(aes(label = label), size = 5, fontface = "bold", color = "#0f172a") +
      scale_fill_gradient(low = "#e0f2fe", high = "#0284c7") +
      labs(x = "Actual class", y = "Predicted class") +
      theme_minimal(base_size = 12) +
      theme(legend.position = "none", panel.grid = element_blank())
  })

  output$cv_ranking_plot <- renderPlot({
    req(!is.null(candidate_ranking))
    df <- candidate_ranking %>%
      mutate(
        model = reorder(model, cv_roc_auc),
        is_best = cv_roc_auc == max(cv_roc_auc)
      )
    ggplot(df, aes(x = cv_roc_auc, y = model, fill = is_best)) +
      geom_col(width = 0.6) +
      geom_errorbarh(
        aes(xmin = cv_roc_auc - cv_std_err, xmax = cv_roc_auc + cv_std_err),
        height = 0.2, color = "#334155"
      ) +
      geom_text(
        aes(label = sprintf("%.3f", cv_roc_auc)),
        hjust = -0.35, size = 3.6, fontface = "bold"
      ) +
      scale_fill_manual(values = c("FALSE" = "#94a3b8", "TRUE" = "#0f4c5c")) +
      coord_cartesian(xlim = c(0.5, 0.92)) +
      labs(x = "Mean 5-Fold CV ROC-AUC (± SE)", y = NULL) +
      theme_minimal(base_size = 12) +
      theme(legend.position = "none", panel.grid.minor = element_blank())
  })

  output$threshold_cv_plot <- renderPlot({
    if (is.null(threshold_cv_df)) {
      plot.new()
      text(0.5, 0.5, "models/threshold_analysis_cv.csv not found. Run source('train_model.R').")
      return()
    }
    long_df <- threshold_cv_df %>%
      pivot_longer(
        cols = c(accuracy, sensitivity, specificity, precision, f1_score),
        names_to = "metric", values_to = "value"
      )
    ggplot(long_df, aes(x = threshold, y = value, color = metric)) +
      geom_line(linewidth = 1) +
      geom_point(size = 2) +
      geom_vline(xintercept = 0.50, linetype = "dotted", color = "#64748b", linewidth = 0.8) +
      geom_vline(xintercept = saved_threshold, linetype = "dashed", color = "#0f172a", linewidth = 0.9) +
      scale_y_continuous(limits = c(0, 1)) +
      labs(x = "Classification threshold", y = "OOF metric value", color = "Metric") +
      theme_minimal(base_size = 12) +
      theme(panel.grid.minor = element_blank())
  })

  output$candidate_ranking_table <- renderDT({
    req(!is.null(candidate_ranking))
    tbl <- candidate_ranking %>%
      mutate(Rank = row_number()) %>%
      select(Rank, Model = model, `CV ROC-AUC` = cv_roc_auc, `Std. Error` = cv_std_err)
    datatable(tbl, rownames = FALSE, options = list(dom = "t", pageLength = 10)) %>%
      formatRound(columns = c("CV ROC-AUC", "Std. Error"), digits = 4)
  })

  test_preds_display <- reactive({
    req(!is.null(test_predictions_df))
    thr <- input$eval_threshold
    test_predictions_df %>%
      mutate(
        Predicted = factor(ifelse(.pred_pos >= thr, "pos", "neg"), levels = c("pos", "neg")),
        Correct = ifelse(Predicted == diabetes, "Yes", "No")
      ) %>%
      select(
        Row = .row,
        Actual = diabetes,
        Predicted,
        `P(pos)` = .pred_pos,
        `P(neg)` = .pred_neg,
        Correct
      )
  })

  output$test_predictions_table <- renderDT({
    datatable(
      test_preds_display(),
      rownames = FALSE,
      filter = "top",
      options = list(pageLength = 10, scrollX = TRUE)
    ) %>%
      formatRound(columns = c("P(pos)", "P(neg)"), digits = 4)
  })

  output$download_test_preds <- downloadHandler(
    filename = function() {
      paste0("test_predictions_thr_", sprintf("%.2f", input$eval_threshold), ".csv")
    },
    content = function(file) {
      readr::write_csv(test_preds_display(), file)
    }
  )

  # ==================== MODEL & DATA TAB ====================

  output$vip_plot <- renderPlot({
    if (is.null(importance_df)) {
      plot.new()
      text(0.5, 0.5, "Variable importance is shown when the selected model uses ranger.")
      return()
    }
    ggplot(importance_df, aes(x = importance, y = reorder(label, importance))) +
      geom_col(fill = "#0f4c5c", width = 0.65) +
      labs(x = "Impurity Importance", y = NULL) +
      theme_minimal(base_size = 12) +
      theme(panel.grid.minor = element_blank())
  })

  render_saved_img <- function(filename) {
    renderImage({
      path <- find_plot_path(filename)
      req(!is.null(path))
      list(src = path, contentType = "image/png", alt = filename)
    }, deleteFile = FALSE)
  }

  output$eda_outcome_img    <- render_saved_img("eda_outcome_distribution.png")
  output$eda_missing_img    <- render_saved_img("eda_missingness.png")
  output$eda_predictors_img <- render_saved_img("eda_predictor_distributions.png")

  output$data_audit_table <- renderDT({
    req(!is.null(data_audit_df))
    datatable(
      data_audit_df %>%
        rename(
          Variable = variable,
          Type = class,
          `Missing (n)` = missing_count,
          `Missing (%)` = missing_percentage
        ),
      rownames = FALSE,
      options = list(dom = "t", pageLength = 10)
    )
  })

  output$desc_summary_table <- renderDT({
    req(!is.null(desc_summary_df))
    datatable(
      desc_summary_df,
      rownames = FALSE,
      options = list(scrollX = TRUE, dom = "t", pageLength = 5)
    ) %>%
      formatRound(columns = setdiff(names(desc_summary_df), "diabetes"), digits = 2)
  })
}

shinyApp(ui = ui, server = server)
