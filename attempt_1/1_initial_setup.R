library(tidyverse)
library(tidymodels)
library(naniar)
set.seed(123)

data <- read_csv("data/train.csv")
test <- read_csv("data/test.csv")

# skimr::skim(data)
# data |> select(amenities) |> view()
# data |> select(description) |> view()

## Cleaning ----

airbnb_train <- data |> 
  select(-c(description, has_availability)) |>
  mutate(
    host_is_superhost = factor(host_is_superhost, levels = c(0, 1),
                               labels = c("No", "Yes")),
    across(where(is.character), ~na_if(.x, "N/A")),
    bathrooms_text = str_replace(bathrooms_text, "[H|h]alf-bath", "0.5"),
    bathrooms = as.numeric(str_remove_all(bathrooms_text, "[A-z]")),
    has_reviews = factor(ifelse(number_of_reviews == 0, F, T)),
    bathrooms_text = NULL,
    has_host_about = !is.na(host_about),
    host_about = NULL,
    local_host = factor(case_when(
      str_detect(host_location, "I[L|l]") & 
        listing_location == "chicago" ~ "Yes",
      str_detect(host_location, "MD|DC|VA") & 
        listing_location == "washington dc" ~ "Yes",
      str_detect(host_location, "NJ|NY") & 
        listing_location == "jersey city" ~ "Yes",
      is.na(host_location) ~ "No information",
      .default = "No"
    )),
    host_location = NULL,
    host_response_rate = parse_number(host_response_rate),
    host_acceptance_rate = parse_number(host_acceptance_rate),
    across(where(is.logical), as.factor),
    num_amenities = str_count(amenities, ",") + 1,
    amenities = NULL,
    maximum_maximum_nights = ifelse(maximum_maximum_nights > 1125,
                                    1125, maximum_maximum_nights),
    minimum_maximum_nights = ifelse(minimum_maximum_nights > 1125,
                                    1125, minimum_maximum_nights),
    maximum_nights_avg_ntm = ifelse(maximum_nights_avg_ntm > 1125,
                                    1125, maximum_nights_avg_ntm),
    maximum_nights = ifelse(maximum_nights > 1125,
                            1125, maximum_nights)
  )



airbnb_test <- test |> 
  select(-c(description, has_availability)) |>
  mutate(
    across(where(is.character), ~na_if(.x, "N/A")),
    bathrooms_text = str_replace(bathrooms_text, "[H|h]alf-bath", "0.5"),
    bathrooms = as.numeric(str_remove_all(bathrooms_text, "[A-z]")),
    has_reviews = factor(ifelse(number_of_reviews == 0, F, T)),
    bathrooms_text = NULL,
    has_host_about = !is.na(host_about),
    host_about = NULL,
    local_host = factor(case_when(
      str_detect(host_location, "I[L|l]") & 
        listing_location == "chicago" ~ "Yes",
      str_detect(host_location, "MD|DC|VA") & 
        listing_location == "washington dc" ~ "Yes",
      str_detect(host_location, "NJ|NY") & 
        listing_location == "jersey city" ~ "Yes",
      is.na(host_location) ~ "No information",
      .default = "No"
    )),
    host_location = NULL,
    host_response_rate = parse_number(host_response_rate),
    host_acceptance_rate = parse_number(host_acceptance_rate),
    across(where(is.logical), as.factor),
    num_amenities = str_count(amenities, ",") + 1,
    amenities = NULL,
    maximum_maximum_nights = ifelse(maximum_maximum_nights > 1125,
                                    1125, maximum_maximum_nights),
    minimum_maximum_nights = ifelse(minimum_maximum_nights > 1125,
                                    1125, minimum_maximum_nights),
    maximum_nights_avg_ntm = ifelse(maximum_nights_avg_ntm > 1125,
                                    1125, maximum_nights_avg_ntm),
    maximum_nights = ifelse(maximum_nights > 1125,
                            1125, maximum_nights)
  )


## Folds ----
airbnb_folds <- airbnb_train |>
  vfold_cv(
    v = 5,
    repeats = 3,
    strata = host_is_superhost)

## Saving ----

save(airbnb_train, airbnb_test, airbnb_folds, 
     file = "attempt_1/data_vars/airbnb_split_folds.rda")

## EDA ----
# ggplot(airbnb_train, aes(cut_number(num_amenities, 3), host_is_superhost)) +
#   geom_boxplot() +
#   ylim(c(0, 1000))
# 
# 
# ggplot(airbnb_train, aes(num_amenities, host_is_superhost)) +
#   geom_point() +
#   ylim(c(0, 1000))

# airbnb_train |> 
#   select(amenities) |> 
#   mutate(amenities = amenities |> 
#            str_remove_all('[\\[\\]]') |> str_to_lower(),
#          amenities = na_if(amenities, ""),
#          id = row_number(),
#          test = str_split(amenities, ",")
#          ) |> 
#   unnest(test) |> 
#   mutate(test = str_trim(test)) |> 
#   select(-amenities) |> 
#   count(test, sort = T)


# skimr::skim(airbnb_train)

# airbnb_train|> filter(is.na(review_scores_rating)) |> view()
# airbnb_train|> filter(is.na(has_availability)) |> view()
# airbnb_train|> filter(is.na(host_response_rate) & is.na(host_acceptance_rate) 
#          & number_of_reviews == 0) |> view()
# airbnb_train|> filter(is.na(host_listings_count) & number_of_reviews == 0) |> view()
# airbnb_train|> filter(is.na(host_listings_count)) |> view()

# gg_miss_upset(airbnb_train, nsets = 25, nintersects = 50,
#               mb.ratio = c(0.4, 0.7))

# miss_var_summary(airbnb_train) |> 
#   filter(n_miss > 0) |> 
#   print(n = 26)
# 
# missing_names <- miss_var_summary(airbnb_train) |> 
#   filter(n_miss > 0) |> 
#   pull(variable)
# 
# airbnb_train|> 
#   select(all_of(missing_names)) |> 
#   gg_miss_var()

# ggplot(airbnb_train, aes(log10_host_is_superhost)) +
#   geom_histogram()

# yj_obj <- bestNormalize::yeojohnson(airbnb$host_is_superhost)
# transformed_data <- yj_obj$x.t
# 
# hist(transformed_data, main = "Transformed", col = "skyblue")

