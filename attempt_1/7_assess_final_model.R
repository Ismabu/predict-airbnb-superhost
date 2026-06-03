# L03 Variable Selection ----
# Assess final model

# Load packprice_log10(s) & set seed ----
library(tidymodels)
library(tidyverse)
library(future)
set.seed(123)

# Handle conflicts
tidymodels_prefer()

load("attempt_1/data_vars/airbnb_split_folds.rda")
# load("attempt_1/results/final_fit_bt.rda")
# load("attempt_1/results/final_fit_rf.rda")
load("attempt_1/results/final_fit_log.rda")


#add predictions to test data

# airbnb_results_bt <- airbnb_test |> 
#   select(id) |> 
#   bind_cols(predict(final_fit_bt, airbnb_test)) |> 
#   rename(predicted = .pred) |> 
#   mutate(predicted = 10^predicted)
# 
# # write_csv(airbnb_results, file = here("submissions/attempt_1.1_bt.csv"))
# 
# airbnb_results_rf <- airbnb_test |> 
#   select(id) |> 
#   bind_cols(predict(final_fit_rf, airbnb_test)) |> 
#   rename(predicted = .pred) |> 
#   mutate(predicted = 10^predicted)
# 
# write_csv(airbnb_results_rf, file = "submissions/attempt_1.1_rf.csv")

airbnb_results_log <- airbnb_test |> 
  select(id) |> 
  bind_cols(predict(final_fit_log, airbnb_test, type = "prob")) |> 
  rename(predicted = .pred_Yes) |> 
  select(id, predicted)

write_csv(airbnb_results_log, file = "submissions/attempt_1_log.csv")

