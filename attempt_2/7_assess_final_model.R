# L03 Variable Selection ----
# Assess final model

# Load packprice_log10(s) & set seed ----
library(tidymodels)
library(tidyverse)
set.seed(123)

# Handle conflicts
tidymodels_prefer()

load("attempt_2/data_vars/airbnb_split_folds.rda")
load("attempt_2/results/final_fit_bt_lgbm_tt.rda")
load("attempt_2/results/final_fit_bt_lgbm_na2.rda")




#add predictions to test data

# #add predictions to test data
airbnb_results_bt_lgbm_tt <- airbnb_test |>
  select(id) |>
  bind_cols(predict(final_fit_bt_lgbm_tt, airbnb_test, type = "prob")) |>
  rename(predicted = .pred_Yes) |>
  select(id, predicted)

write_csv(airbnb_results_bt_lgbm_tt,
          file = "submissions/attempt_2.0_bt_lgbm_tt.csv")

#add predictions to test data
airbnb_results_bt_lgbm_na2 <- airbnb_test |>
  select(id) |>
  bind_cols(predict(final_fit_bt_lgbm_na2, airbnb_test, type = "prob")) |>
  rename(predicted = .pred_Yes) |>
  select(id, predicted)

write_csv(airbnb_results_bt_lgbm_na2,
          file = "submissions/attempt_2.1.0_bt_lgbm_na.csv")
