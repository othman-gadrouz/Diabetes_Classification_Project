
# ============================================================
# Diabetes Classification with R and Shiny
# Helper functions
# ============================================================

# Create a directory if it does not exist
create_dir <- function(path) {
  if (!dir.exists(path)) {
    dir.create(path, recursive = TRUE)
  }
}

# Save a ggplot figure
save_plot <- function(plot, filename, width = 8, height = 5) {
  ggplot2::ggsave(
    filename = filename,
    plot = plot,
    width = width,
    height = height,
    dpi = 300
  )
}

# Calculate classification metrics from actual labels
# and predicted labels
calculate_classification_metrics <- function(truth, prediction) {
  
  truth <- factor(truth, levels = c("pos", "neg"))
  prediction <- factor(prediction, levels = c("pos", "neg"))
  
  tibble::tibble(
    accuracy = yardstick::accuracy_vec(truth, prediction),
    sensitivity = yardstick::sens_vec(truth, prediction),
    specificity = yardstick::spec_vec(truth, prediction),
    precision = yardstick::precision_vec(truth, prediction),
    f1_score = yardstick::f_meas_vec(truth, prediction)
  )
}
