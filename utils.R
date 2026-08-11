###-------------------------------------------------------------------###
# Shared utility functions for Price Prediction Using R
# Source this file at the top of any script that needs Month_to_Quarter.
###-------------------------------------------------------------------###

# Converts a data frame of monthly values to quarterly averages.
# Expects `data` to have monthly observations in its first column,
# beginning in January, with exactly (n_quarters * 3) rows.
Month_to_Quarter <- function(data) {
  n_quarters <- nrow(data) %/% 3
  result <- sapply(seq_len(n_quarters), function(q) {
    rows <- ((q - 1) * 3 + 1):(q * 3)
    mean(data[rows, 1])
  })
  data.frame(result)
}
