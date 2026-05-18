# L03 Variable Selection ----
# Setup preprocessing/recipes/feature engineering

# Load package(s) ----
library(tidyverse)
library(tidymodels)
library(here)

# handle common conflicts
tidymodels_prefer()

# load training data & variable selection results ----
load(here("data/airbnb_split_folds.rda"))
load(here("var_select/imp_var_lasso.rda"))

numeric_vars <- airbnb_train  |> 
  select(where(is.numeric)) |> 
  colnames()

factor_vars <- airbnb_train |> 
  select(where(is.factor), where(is.character),
         last_review, first_review, host_since) |> 
  colnames()

###############################################################################
# Recipe with variables selected by lasso
###############################################################################

## prep ----
imp_numeric_lasso <- imp_var_lasso[imp_var_lasso %in% numeric_vars]

n_level_lasso <- map_vec(
  factor_vars,
  \(x) str_starts(imp_var_lasso, pattern = x) |> 
    sum()
)

names(n_level_lasso) <- factor_vars

imp_factor_lasso <- enframe(n_level_lasso) |> 
  filter(value != 0) |> 
  pull(name)

var_keep_lasso <- c(imp_numeric_lasso, imp_factor_lasso)
var_rm_lasso <- setdiff(colnames(airbnb_train), 
                        c(var_keep_lasso, "price"))

## EDA ----

# ggplot(airbnb_train, aes(accommodates)) +
#   geom_histogram()
# 
# ggplot(airbnb_train, aes(bedrooms)) +
#   geom_histogram()
# 
# ggplot(airbnb_train, aes(calculated_host_listings_count_shared_rooms)) +
#       geom_histogram()

## Recipes -----
# linear recipe --

recipe_linear <- recipe(price ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_novel(all_nominal_predictors()) |> 
  step_string2factor(all_nominal_predictors()) |> 
  step_impute_knn(review_scores_location) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors()) |> 
  step_normalize(all_predictors())

# recipe_linear |>
#   prep() |>
#   bake(new_data = NULL)

save(recipe_linear, file = here("attempt_1/recipes/recipe_linear.rda"))

recipe_linear_yj <- recipe(price ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_novel(all_nominal_predictors()) |> 
  step_string2factor(all_nominal_predictors()) |> 
  step_impute_knn(review_scores_location) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_YeoJohnson(bedrooms, accomodates, host_total_listings_count,
                  calculated_host_listings_count_entire_homes) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors()) |> 
  step_normalize(all_predictors())

# check <- recipe_linear_yj |>
#   prep() |>
#   bake(new_data = NULL)
# 
# ggplot(check, aes(accommodates)) + 
#   geom_histogram()
# 
# ggplot(check, aes(bedrooms)) + 
#   geom_histogram()

# ggplot(check, aes(calculated_host_listings_count_shared_rooms)) +
#   geom_histogram()

save(recipe_linear_yj, file = here("attempt_1/recipes/recipe_linear_yj.rda"))

# Tree recipe --

recipe_tree <- recipe(price ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_novel(all_nominal_predictors()) |> 
  step_string2factor(all_nominal_predictors()) |> 
  step_impute_knn(review_scores_location) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_dummy(all_nominal_predictors(), one_hot = T) |> 
  step_zv(all_predictors())

# check <- recipe_tree |>
#   prep() |>
#   bake(new_data = NULL) #(184 columns)

save(recipe_tree, file = here("attempt_1/recipes/recipe_tree.rda"))

# mars recipe --

recipe_mars <- recipe(price ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_novel(all_nominal_predictors()) |> 
  step_string2factor(all_nominal_predictors()) |> 
  step_impute_knn(review_scores_location) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors()) 

save(recipe_mars, file = here("attempt_1/recipes/recipe_mars.rda"))

recipe_mars_yj <- recipe(price ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_novel(all_nominal_predictors()) |> 
  step_string2factor(all_nominal_predictors()) |> 
  step_impute_knn(review_scores_location) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_YeoJohnson(bedrooms, accomodates, host_total_listings_count,
                  calculated_host_listings_count_entire_homes) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors()) 

save(recipe_mars_yj, file = here("attempt_1/recipes/recipe_mars_yj.rda"))

# Neural network recipe --

recipe_nn <- recipe(price ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_novel(all_nominal_predictors()) |> 
  step_string2factor(all_nominal_predictors()) |> 
  step_impute_knn(review_scores_location) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_dummy(all_nominal_predictors(), one_hot = T) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors()) |> 
  step_normalize(all_predictors())

save(recipe_nn, file = here("attempt_1/recipes/recipe_nn.rda"))

recipe_nn_yj <- recipe(price ~., data = airbnb_train) |> 
  step_rm(any_of(!!(var_rm_lasso))) |> 
  step_novel(all_nominal_predictors()) |> 
  step_string2factor(all_nominal_predictors()) |> 
  step_impute_knn(review_scores_location) |> 
  step_impute_median(all_numeric_predictors()) |> 
  step_impute_mode(all_nominal_predictors()) |> 
  step_YeoJohnson(bedrooms, accomodates, host_total_listings_count,
                  calculated_host_listings_count_entire_homes) |> 
  step_dummy(all_nominal_predictors(), one_hot = T) |> 
  step_nzv(all_predictors()) |> 
  step_corr(all_predictors()) |> 
  step_normalize(all_predictors())

save(recipe_nn_yj, file = here("attempt_1/recipes/recipe_nn_yj.rda"))

