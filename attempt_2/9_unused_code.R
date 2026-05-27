### DARTVC SELECTION CODE 

# # L03 Variable Selection ----
# # Variable selection using random forest
# 
# # Load package(s) ----
# library(tidyverse)
# library(tidymodels)
# library(textrecipes)
# library(future)
# library(bayesVC)
# 
# 
# # handle common conflicts
# tidymodels_prefer()
# 
# # parallel processing ----
# plan(multisession, workers = 10)
# 
# # create resamples/folds ----
# load("attempt_2/data_vars/airbnb_split_folds.rda")
# 
# # basic recipe ----
# recipe_basic <- recipe(price ~., data = airbnb_train) |> 
#   step_rm(id) |> 
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |> 
#   step_mutate(across(contains("year"), as.character)) |> 
#   step_tokenize(amenities, host_about, description) |> 
#   step_tokenfilter(amenities, host_about, description,
#                    max_tokens = 1000) |> 
#   step_tfidf(amenities, host_about, description) |> 
#   step_unknown(first_review_year, last_review_year, host_since_year, 
#                host_location, new_level = "None") |> 
#   step_string2factor(all_nominal_predictors()) |>
#   step_impute_knn(starts_with("review"), host_response_rate,
#                   host_acceptance_rate, host_neighbourhood) |> 
#   step_impute_median(all_numeric_predictors()) |> 
#   step_impute_mode(all_nominal_predictors()) |> 
#   step_dummy(all_nominal_predictors(), one_hot = T) |> 
#   step_zv(all_predictors())
# 
# check <- recipe_basic |> 
#   prep() |> 
#   bake(new_data = NULL)
# 
# y <- check$price
# 
# X <- check |> 
#   select(-price) |> 
#   as.matrix()
# 
# dartvc_result <- DartVC(
#   y = y,
#   X = X,
#   seed = 123,
#   Lrep = 10,
#   backend = "BART",
#   mode = "regression"
# )
# 
# # 5. Identify the selected variables
# imp_var_dartvc <- colnames(check[dartvc_result$pos_idx])
# 
# save(imp_var_dartvc, file = "attempt_2/data_vars/imp_var_dartvc.rda")

############################################################################
############################################################################
### LASSO SELECTION CODE

# # L03 Variable Selection ----
# # Variable selection using lasso regression
# 
# # load package(s) ----
# library(tidyverse)
# library(tidymodels)
# library(textrecipes)
# library(future)
# 
# # handle common conflicts
# tidymodels_prefer()
# 
# # parallel processing ----
# plan(multisession, workers = 10)
# 
# # create resamples/folds ----
# load("attempt_2/data_vars/airbnb_split_folds.rda")
# 
# set.seed(123)
# 
# lasso_folds <- airbnb_train |> 
#   vfold_cv(v = 5, repeats = 1, strata = price)
# # basic recipe ----
# 
# recipe_basic <- recipe(price ~., data = airbnb_train) |> 
#   step_rm(id) |> 
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |> 
#   step_mutate(across(contains("year"), as.character)) |>
#   step_tokenize(amenities, host_about, description) |> 
#   step_texthash(amenities, host_about, description) |> 
#   step_novel(all_nominal_predictors()) |>
#   step_unknown(first_review_year, last_review_year, host_since_year, 
#                host_location, new_level = "None") |> 
#   step_string2factor(all_nominal_predictors()) |>
#   step_impute_knn(starts_with("review"), host_response_rate,
#                   host_acceptance_rate, host_neighbourhood) |> 
#   step_impute_median(all_numeric_predictors()) |> 
#   step_impute_mode(all_nominal_predictors()) |> 
#   step_dummy(all_nominal_predictors()) |> 
#   step_nzv(all_predictors()) |> 
#   step_normalize(all_predictors())
# 
# #tmp <- prep(recipe_basic) |> bake(new_data = NULL)
# 
# # model specifications ----
# lasso_mod <- linear_reg(
#   mixture = 1,
#   penalty = tune()
# ) |> 
#   set_mode("regression") |> 
#   set_engine("glmnet") 
#   
# 
# # define workflows ----
# lasso_wflow <-
#   workflow() |> 
#   add_model(lasso_mod) |> 
#   add_recipe(recipe_basic)
# 
# 
# # hyperparameter tuning values ----
# 
# lasso_params <- extract_parameter_set_dials(lasso_mod) |> 
#   update(penalty = penalty(c(-5,-0.2)))
# 
# # build tuning grid
# lasso_grid <- grid_regular(lasso_params, levels = 5)
# 
# # fit workflow/model ----
# lasso_tuned <- lasso_wflow |> 
#   tune_grid(
#     resamples = lasso_folds,
#     grid = lasso_grid,
#     metrics = metric_set(mae),
#     control = control_grid(save_workflow = T)
#   )
#   
# # extract best model (optimal tuning parameters)
# # autoplot(lasso_tuned, metric = "mae")
# # show_best(lasso_tuned, metric = "mae")
# # select_best(lasso_tuned, metric = "mae")
# 
# optimal_wflow <- extract_workflow(lasso_tuned) |> 
#   finalize_workflow(select_best(lasso_tuned, metric = "mae"))
# # fit best model/results
# 
# var_select_fit_lasso <- fit(optimal_wflow, airbnb_train)
# 
# # write out variable selection results ----
# imp_var_lasso <- var_select_fit_lasso |> 
#   tidy() |> 
#   filter(estimate != 0) |> 
#   pull(term)
# 
# save(imp_var_lasso, file = "attempt_2/data_vars/imp_var_lasso.rda")

############################################################################
############################################################################
### RANDOM FOREST SELECTION CODE

# # L03 Variable Selection ----
# # Variable selection using random forest
# 
# # Load package(s) ----
# library(tidyverse)
# library(tidymodels)
# library(textrecipes)
# library(future)
# 
# # handle common conflicts
# tidymodels_prefer()
# 
# # parallel processing ----
# plan(multisession, workers = 10)
# 
# # create resamples/folds ----
# load("attempt_2/data_vars/airbnb_split_folds.rda")
# 
# set.seed(123)
# 
# rf_folds <- airbnb_train |> 
#   vfold_cv(v = 5, repeats = 1, strata = price)
# 
# 
# # basic recipe ----
# recipe_basic <- recipe(price ~., data = airbnb_train) |> 
#   step_rm(id) |> 
#   step_date(host_since, first_review, last_review, features = "year",
#             keep_original_cols = F) |> 
#   step_mutate(across(contains("year"), as.character)) |>
#   step_tokenize(amenities, host_about, description) |> 
#   step_texthash(amenities, host_about, description) |> 
#   step_novel(all_nominal_predictors()) |>
#   step_unknown(first_review_year, last_review_year, host_since_year, 
#                host_location, new_level = "None") |> 
#   step_string2factor(all_nominal_predictors()) |>
#   step_impute_knn(starts_with("review"), host_response_rate,
#                   host_acceptance_rate, host_neighbourhood) |> 
#   step_impute_median(all_numeric_predictors()) |> 
#   step_impute_mode(all_nominal_predictors()) |> 
#   step_dummy(all_nominal_predictors(), one_hot = T) |> 
#   step_zv(all_predictors())
# 
# # check <- recipe_basic |> 
# #   prep() |> 
# #   bake(new_data = NULL)
# 
# # model specifications ----
# rf_mod <- rand_forest(min_n = tune(), 
#                       mtry = tune(),
#                       trees = 1000) |> 
#   set_mode("regression") |> 
#   set_engine("ranger", importance = "impurity") 
# 
# 
# # define workflows ----
# rf_wflow <-
#   workflow() |> 
#   add_model(rf_mod) |> 
#   add_recipe(recipe_basic)
# 
# 
# # hyperparameter tuning values ----
# 
# rf_params <- extract_parameter_set_dials(rf_mod) |> 
#   update(mtry = mtry(c(25,75)))
# 
# # build tuning grid
# rf_grid <- grid_regular(rf_params, levels = 3)
# 
# # fit workflow/model ----
# rf_tuned <- rf_wflow |> 
#   tune_grid(
#     resamples = rf_folds,
#     grid = rf_grid,
#     metrics = metric_set(mae),
#     control = control_grid(save_workflow = T)
#   )
# 
# # extract best model (optimal tuning parameters)
# 
# # autoplot(rf_tuned, metric = "mae")
# 
# optimal_wflow <- extract_workflow(rf_tuned) |> 
#   finalize_workflow(select_best(rf_tuned, metric = "mae"))
# # fit best model/results
# 
# var_select_fit_rf <- fit(optimal_wflow, airbnb_train)
# 
# # write out variable selection results ----
# vip::vi(var_select_fit_rf)
# 
# imp_var_rf <- vip::vi(var_select_fit_rf) |> 
#   arrange(desc(Importance)) |> 
#   filter(Importance > 10) |> 
#   pull(Variable)
# 
# save(imp_var_rf, file = "attempt_2/data_vars/imp_var_rf.rda")

############################################################################
############################################################################
### UNUSED RECIPES AND LASSO SELCTION

# 
# numeric_vars <- airbnb_train  |> 
#   select(where(is.numeric)) |> 
#   colnames()
# 
# factor_vars <- airbnb_train |> 
#   select(where(is.factor), where(is.character),
#          last_review, first_review, host_since) |> 
#   colnames()
# 
# ###############################################################################
# # Recipe with variables selected by lasso
# ###############################################################################
# 
# ## prep ----
# imp_numeric_lasso <- imp_var_lasso[imp_var_lasso %in% numeric_vars]
# 
# n_level_lasso <- map_vec(
#   factor_vars,
#   \(x) str_starts(imp_var_lasso, pattern = x) |> 
#     sum()
# )
# 
# names(n_level_lasso) <- factor_vars
# 
# imp_factor_lasso <- enframe(n_level_lasso) |> 
#   filter(value != 0) |> 
#   pull(name)
# 
# var_keep_lasso <- c(imp_numeric_lasso, imp_factor_lasso)
# var_rm_lasso <- setdiff(colnames(airbnb_train), 
#                         c(var_keep_lasso, "price"))
# 
# ## EDA ----
# 
# # ggplot(airbnb_train, aes(accommodates)) +
# #   geom_histogram()
# # 
# # ggplot(airbnb_train, aes(bedrooms)) +
# #   geom_histogram()
# # 
# # ggplot(airbnb_train, aes(calculated_host_listings_count_shared_rooms)) +
# #       geom_histogram()
# 
# ## Recipes -----
# # linear recipe --
# 
# recipe_linear_lasso <- recipe(price ~., data = airbnb_train) |> 
#   step_rm(any_of(!!(var_rm_lasso))) |> 
#   step_novel(all_nominal_predictors()) |> 
#   step_string2factor(all_nominal_predictors()) |> 
#   step_impute_knn(review_scores_location) |> 
#   step_impute_median(all_numeric_predictors()) |> 
#   step_impute_mode(all_nominal_predictors()) |> 
#   step_dummy(all_nominal_predictors()) |> 
#   step_nzv(all_predictors()) |> 
#   step_corr(all_predictors()) |> 
#   step_normalize(all_predictors())
# 
# save(recipe_linear_lasso, 
#      file = "attempt_2/recipes/recipe_linear_lasso.rda")
# 
# #----
# recipe_linear_yj <- recipe(price ~., data = airbnb_train) |> 
#   step_rm(any_of(!!(var_rm_lasso))) |> 
#   step_novel(all_nominal_predictors()) |> 
#   step_string2factor(all_nominal_predictors()) |> 
#   step_impute_knn(review_scores_location) |> 
#   step_impute_median(all_numeric_predictors()) |> 
#   step_impute_mode(all_nominal_predictors()) |> 
#   step_YeoJohnson(bedrooms, accomodates, host_total_listings_count,
#                   calculated_host_listings_count_entire_homes) |> 
#   step_dummy(all_nominal_predictors()) |> 
#   step_nzv(all_predictors()) |> 
#   step_corr(all_predictors()) |> 
#   step_normalize(all_predictors())
# 
# # check <- recipe_linear_yj |>
# #   prep() |>
# #   bake(new_data = NULL)
# # 
# # ggplot(check, aes(accommodates)) + 
# #   geom_histogram()
# # 
# # ggplot(check, aes(bedrooms)) + 
# #   geom_histogram()
# 
# # ggplot(check, aes(calculated_host_listings_count_shared_rooms)) +
# #   geom_histogram()
# 
# save(recipe_linear_yj, file = "attempt_2/recipes/recipe_linear_yj.rda")
# 
# # Tree recipe --
# 
# recipe_tree_lasso <- recipe(price ~., data = airbnb_train) |> 
#   step_rm(any_of(!!(var_rm_lasso))) |> 
#   step_novel(all_nominal_predictors()) |> 
#   step_string2factor(all_nominal_predictors()) |> 
#   step_impute_knn(review_scores_location) |> 
#   step_impute_median(all_numeric_predictors()) |> 
#   step_impute_mode(all_nominal_predictors()) |> 
#   step_dummy(all_nominal_predictors(), one_hot = T) |> 
#   step_zv(all_predictors())
# 
# # check <- recipe_tree |>
# #   prep() |>
# #   bake(new_data = NULL) #(184 columns)
# 
# save(recipe_tree_lasso, 
#      file = "attempt_2/recipes/recipe_tree_lasso.rda")
#----
# # mars recipe --
# 
# recipe_mars <- recipe(price ~., data = airbnb_train) |> 
#   step_rm(any_of(!!(var_rm_lasso))) |> 
#   step_novel(all_nominal_predictors()) |> 
#   step_string2factor(all_nominal_predictors()) |> 
#   step_impute_knn(review_scores_location) |> 
#   step_impute_median(all_numeric_predictors()) |> 
#   step_impute_mode(all_nominal_predictors()) |> 
#   step_dummy(all_nominal_predictors()) |> 
#   step_nzv(all_predictors()) |> 
#   step_corr(all_predictors()) 
# 
# save(recipe_mars, file = "attempt_2/recipes/recipe_mars.rda")
# 
# recipe_mars_yj <- recipe(price ~., data = airbnb_train) |> 
#   step_rm(any_of(!!(var_rm_lasso))) |> 
#   step_novel(all_nominal_predictors()) |> 
#   step_string2factor(all_nominal_predictors()) |> 
#   step_impute_knn(review_scores_location) |> 
#   step_impute_median(all_numeric_predictors()) |> 
#   step_impute_mode(all_nominal_predictors()) |> 
#   step_YeoJohnson(bedrooms, accomodates, host_total_listings_count,
#                   calculated_host_listings_count_entire_homes) |> 
#   step_dummy(all_nominal_predictors()) |> 
#   step_nzv(all_predictors()) |> 
#   step_corr(all_predictors()) 
# 
# save(recipe_mars_yj, file = "attempt_2/recipes/recipe_mars_yj.rda")
# 
# # Neural network recipe --
# 
# recipe_nn <- recipe(price ~., data = airbnb_train) |> 
#   step_rm(any_of(!!(var_rm_lasso))) |> 
#   step_novel(all_nominal_predictors()) |> 
#   step_string2factor(all_nominal_predictors()) |> 
#   step_impute_knn(review_scores_location) |> 
#   step_impute_median(all_numeric_predictors()) |> 
#   step_impute_mode(all_nominal_predictors()) |> 
#   step_dummy(all_nominal_predictors(), one_hot = T) |> 
#   step_nzv(all_predictors()) |> 
#   step_corr(all_predictors()) |> 
#   step_normalize(all_predictors())
# 
# save(recipe_nn, file = "attempt_2/recipes/recipe_nn.rda")
# 
# recipe_nn_yj <- recipe(price ~., data = airbnb_train) |> 
#   step_rm(any_of(!!(var_rm_lasso))) |> 
#   step_novel(all_nominal_predictors()) |> 
#   step_string2factor(all_nominal_predictors()) |> 
#   step_impute_knn(review_scores_location) |> 
#   step_impute_median(all_numeric_predictors()) |> 
#   step_impute_mode(all_nominal_predictors()) |> 
#   step_YeoJohnson(bedrooms, accomodates, host_total_listings_count,
#                   calculated_host_listings_count_entire_homes) |> 
#   step_dummy(all_nominal_predictors(), one_hot = T) |> 
#   step_nzv(all_predictors()) |> 
#   step_corr(all_predictors()) |> 
#   step_normalize(all_predictors())
# 
# save(recipe_nn_yj, file = "attempt_2/recipes/recipe_nn_yj.rda")
# 


