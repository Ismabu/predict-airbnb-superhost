# Model selection/comparison & analysis

# Load package(s) & set seed ----
library(tidymodels)
library(tidyverse)
library(here)

# Handle conflicts
tidymodels_prefer()

# load(here("attempt_2/results/tune_bt_lightgbm.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_wide.rda"))
load(here("attempt_2/results/tune_bt_lightgbm_tt.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_nn.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_na.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_tf.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_geo.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_ratio.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_all.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_oa.rda"))
# load(here("attempt_2/results/tune_bt_xg_na.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_na2.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_geo2.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_oa2.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_cor.rda"))
# load(here("attempt_2/results/tune_bt_lightgbm_len.rda"))



model_results <- as_workflow_set(
  # bt = tune_bt_lightgbm,
  # bt_wide = tune_bt_lightgbm_wide,
  bt_tt = tune_bt_lightgbm_tt,
  # bt_na = tune_bt_lightgbm_na,
  # bt_tf = tune_bt_lightgbm_tf,
  # bt_geo= tune_bt_lightgbm_geo,
  # bt_ratio= tune_bt_lightgbm_ratio,
  # bt_all= tune_bt_lightgbm_all,
  # bt_xg_na = tune_bt_xg_na,
  # bt_oa = tune_bt_lightgbm_oa,
  # bt_na2= tune_bt_lightgbm_na2,
  # bt_geo2= tune_bt_lightgbm_geo2,
  # bt_oa2= tune_bt_lightgbm_oa2,
  # bt_cor= tune_bt_lightgbm_cor,
  # bt_len= tune_bt_lightgbm_len,
  
)

model_results |> 
  collect_metrics() |>  
  filter(.metric == "mae") |>  
  slice_min(mean, with_ties = F, by = wflow_id) |> 
  arrange(mean) |> 
  select(Model = wflow_id, MAE = mean, 'Std Error' = std_err, n) |> 
  knitr::kable()

select_best(tune_bt_lightgbm_tt, metric = "mae")
autoplot(tune_bt_lightgbm_tt, metric = "mae")
# autoplot(tune_bt_lightgbm_wide, metric = "mae")
# autoplot(tune_bt_lightgbm_tf, metric = "mae")
# autoplot(tune_bt_lightgbm_geo, metric = "mae")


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
#   filter(.metric == "mae") |> 
#   slice_min(mean, by = wflow_id) |> 
#   left_join(runtime, by = "wflow_id") |> 
#   arrange(mean) |> 
#   select(
#     Model = wflow_id, mae = mean, `Std Error` = std_err,
#     `Runtime (sec)` = runtime)
# 
# save(results_tbl, file = "results/results_tbl.rda")
