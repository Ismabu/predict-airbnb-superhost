# Model selection/comparison & analysis

# Load package(s) & set seed ----
library(tidymodels)
library(tidyverse)


# Handle conflicts
tidymodels_prefer()

load("attempt_1/results/log_fit.rda")
# load("attempt_1/results/log_fit_yj.rda")
# load("attempt_1/results/tune_mars.rda")
# load("attempt_1/results/tune_mars_yj.rda")
# load("attempt_1/results/tune_svm_poly.rda")
# load("attempt_1/results/tune_svm_poly_yj.rda")
# load("attempt_1/results/tune_svm_radial.rda")
# load("attempt_1/results/tune_svm_radial_yj.rda")
# load("attempt_1/results/tune_rf.rda")
# load("attempt_1/results/tune_bt.rda")
# load("attempt_1/results/tune_nn.rda")
# load("attempt_1/results/tune_nn_yj.rda")
# load("attempt_1/results/tune_knn.rda")
# load("attempt_1/results/tune_knn_yj.rda")



#model results table

# model_results <- as_workflow_set(
#   poly_lasso = tune_svm_poly_rec1,
#   poly_rf = tune_svm_poly_rec2,
#   poly_dartvc = tune_svm_poly_rec3,
#   radial_lasso = tune_svm_radial_rec1,
#   radial_rf = tune_svm_radial_rec2,
#   radial_dartvc = tune_svm_radial_rec3
# )

model_results <- as_workflow_set(
  log = log_fit
  # log_yj = log_fit_yj,
  # mars = tune_mars,
  # mars_yj = tune_mars_yj,
  # svm_poly = tune_svm_poly,
  # svm_poly_yj = tune_svm_poly_yj,
  # svm_radial = tune_svm_radial,
  # svm_radial_yj = tune_svm_radial_yj,
  # rf = tune_rf,
  # bt = tune_bt,
  # nn = tune_nn,
  # nn_yj = tune_nn_yj,
  # knn = tune_knn,
  # knn_yj = tune_knn_yj
)

model_results |> 
  collect_metrics() |>  
  filter(.metric == "roc_auc") |>  
  slice_max(mean, with_ties = F, by = wflow_id) |> 
  arrange(mean) |> 
  select(Model = wflow_id, roc_auc = mean, 'Std Error' = std_err, n) |> 
  knitr::kable()

# autoplot(tune_bt, metric = "roc_auc")

# runtime <- bind_rows(
#   tictoc_svm_poly_rec1   |> mutate(wflow_id = "poly_lasso"),
#   tictoc_svm_poly_rec2   |> mutate(wflow_id = "poly_rf"),
#   tictoc_svm_poly_rec3   |> mutate(wflow_id = "poly_dartvc"),
#   tictoc_svm_radial_rec1 |> mutate(wflow_id = "radial_lasso"),
#   tictoc_svm_radial_rec2 |> mutate(wflow_id = "radial_rf"),
#   tictoc_svm_radial_rec3 |> mutate(wflow_id = "radial_dartvc")
# ) |> 
#   select(wflow_id, runtime)
# 
# results_tbl <- model_results |> 
#   collect_metrics() |> 
#   filter(.metric == "roc_auc") |> 
#   slice_max(mean, by = wflow_id) |> 
#   left_join(runtime, by = "wflow_id") |> 
#   arrange(mean) |> 
#   select(
#     Model = wflow_id, roc_auc = mean, `Std Error` = std_err,
#     `Runtime (sec)` = runtime)
# 
# save(results_tbl, file = "results/results_tbl.rda")
