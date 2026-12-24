# Download/load the synthetic dataset from the current CRAN mlbench package.
# Requires mlbench >= 2.1-11.
if (!requireNamespace("mlbench", quietly = TRUE)) {
  install.packages("mlbench")
}
if (packageVersion("mlbench") < "2.1-11") {
  stop("Please update mlbench to version 2.1-11 or later: install.packages('mlbench')")
}
data("SynthDiabetes2", package = "mlbench")
dir.create("data", showWarnings = FALSE)
utils::write.csv(SynthDiabetes2, "data/SynthDiabetes2.csv",
                 row.names = FALSE, na = "")
message("Saved synthetic dataset to data/SynthDiabetes2.csv")
