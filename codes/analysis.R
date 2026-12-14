# Replication code for "Beyond Male Backlash: Gender Attitudes and Partisan
# Evaluations among Young South Koreans, 2020-2026"
#
#   Rscript analysis.R        (run from this folder)
#
# Reproduces the estimates of analysis.py, plus the measurement-invariance tests,
# and writes them to results/R/ under the same file names.

suppressPackageStartupMessages({
  library(sandwich)
  library(lavaan)
})

OUT <- file.path("results", "R")
YEARS <- c(2020, 2022, 2025, 2026)
AGE_GROUPS <- c("20-29", "30-39", "40-49", "50-59", "60+")
REGIONS <- c("Seoul", "Yeongnam", "Honam", "Other")
PARTIES <- c("Independent", "Democratic", "Conservative", "Other")
EMPLOYMENT <- c("Regular", "Non-regular", "Self-employed or family", "Unemployed", "Student", "Other not employed")
ITEMS <- c("hostile1", "hostile2", "hostile3")

# Controls in the models of party warmth
DEMOGRAPHIC <- "age + region + education + income"
ATTITUDINAL <- paste(DEMOGRAPHIC, "+ econ_past + econ_future + north + immigration_economy + immigration_society + redistribution")
FULL <- paste(ATTITUDINAL, "+ party + ideology")
SPECS <- list(Demographic = DEMOGRAPHIC, Attitudinal = ATTITUDINAL, Full = FULL)
SLOPES <- list(Women = "hostility_c", Men = c("hostility_c", "male:hostility_c"), `Men minus women` = "male:hostility_c")

# Estimators of the gender gaps: covariates, weight
COMPOSITION <- " + age + I(age^2) + region + education + income + employment"
ESTIMATORS <- list(Unadjusted = list("", NULL), Adjusted = list(COMPOSITION, NULL), Weighted = list("", "weight"))
MDE <- qnorm(.975) + qnorm(.80)   # minimum detectable effect, 80% power


load_data <- function() {
  d <- do.call(rbind, lapply(YEARS, function(y) {
    z <- read.csv(sprintf("data/%d_identity_data.csv", y))
    if (is.null(z$reform)) z$reform <- NA
    cbind(year = y, z)
  }))
  d$region <- factor(d$region, REGIONS)
  d$party <- factor(d$party, PARTIES)
  d$employment <- factor(d$employment, EMPLOYMENT)
  d$sex <- ifelse(d$male == 1, "Men", "Women")
  d$cell <- paste(d$year, d$sex)
  d$young <- as.integer(d$age >= 20 & d$age <= 39)
  d$age_group <- cut(d$age, c(19, 29, 39, 49, 59, 110), AGE_GROUPS)
  d$hostility <- rowMeans(d[, ITEMS])
  d$hostility_c <- d$hostility - 3
  d$redistribution <- rowMeans(d[, c("redistribution1", "redistribution2", "redistribution3")])
  d$extremity <- abs(d$ideology - 5)
  d$higher_right <- pmax(d$conservative, d$reform)
  d$independent <- as.integer(d$party == "Independent")
  d$university <- as.integer(d$education >= 5)
  d$education_band <- cut(d$education, c(0, 3, 4, 6), c("High school or less", "Two-year college", "University or more"))
  d
}

# OLS (or WLS) with HC3 standard errors
fit <- function(formula, data, weight = NULL) {
  data$.w <- if (is.null(weight)) 1 else data[[weight]]
  m <- lm(as.formula(formula), data, weights = .w)
  stopifnot(!anyNA(coef(m)))
  m$V <- vcovHC(m, type = "HC3")
  m
}

contrast <- function(m, vector) {
  estimate <- sum(vector * coef(m))
  se <- sqrt(drop(t(vector) %*% m$V %*% vector))
  data.frame(estimate = estimate, se = se, p = 2 * pnorm(-abs(estimate / se)),
             low = estimate - qnorm(.975) * se, high = estimate + qnorm(.975) * se)
}

pick <- function(m, terms) as.numeric(names(coef(m)) %in% terms)

bind <- function(rows) do.call(rbind, rows)

mean_ci <- function(x) {
  x <- x[!is.na(x)]
  se <- sd(x) / sqrt(length(x))
  half <- qt(.975, length(x) - 1) * se
  data.frame(n = length(x), mean = mean(x), sd = sd(x), se = se, low = mean(x) - half, high = mean(x) + half)
}

alpha <- function(items) {
  k <- ncol(items)
  k / (k - 1) * (1 - sum(apply(items, 2, var)) / var(rowSums(items)))
}

# Raking weights: each gender is raked, wave by wave, to its own pooled distribution
rake <- function(z, targets, tol = 1e-10) {
  w <- rep(1, nrow(z))
  for (i in 1:1000) {
    before <- w
    for (v in names(targets)) {
      key <- as.character(z[[v]])
      share <- tapply(w, key, sum) / sum(w)
      w <- w * targets[[v]][key] / share[key]
    }
    if (max(abs(w - before)) < tol) break
  }
  as.numeric(w / mean(w))
}

raking_weights <- function(young, margins = c("age_group", "region", "education_band", "employment"), cap = 5) {
  w <- rep(NA_real_, nrow(young))
  for (sex in c("Men", "Women")) {
    rows <- which(young$sex == sex)
    targets <- lapply(setNames(margins, margins), function(v) prop.table(table(as.character(young[[v]][rows]))))
    for (y in YEARS) {
      i <- rows[young$year[rows] == y]
      wy <- pmin(rake(young[i, ], targets), cap)
      w[i] <- wy / mean(wy)
    }
  }
  w
}

# Table 2 and Measures section: samples and reliability of the hostility index
samples <- function(d) {
  bind(lapply(YEARS, function(y) {
    z <- d[d$year == y, ]
    young <- z[z$young == 1, ]
    data.frame(year = y, n = nrow(z), age_min = min(z$age), age_max = max(z$age), n_18_19 = sum(z$age < 20),
               n_20_39 = nrow(young), men_20_39 = sum(young$male == 1), women_20_39 = sum(young$male == 0),
               complete_cases_20_39 = sum(!is.na(young$ideology)),
               alpha_all = alpha(z[, ITEMS]), alpha_young_men = alpha(young[young$male == 1, ITEMS]),
               alpha_young_women = alpha(young[young$male == 0, ITEMS]))
  }))
}

# Table S3: means and sample composition, adults aged 20-39
means <- function(data, by, variables) {
  rows <- list()
  for (z in split(data, data[by], drop = TRUE)) for (v in variables) {
    if (sum(!is.na(z[[v]])) > 1)
      rows[[length(rows) + 1]] <- cbind(z[1, by, drop = FALSE], variable = v, mean_ci(z[[v]]), row.names = NULL)
  }
  bind(rows)
}

composition <- function(young) {
  bind(lapply(split(young, list(young$sex, young$year)), function(z) {
    r <- data.frame(year = z$year[1], sex = z$sex[1], n = nrow(z), mean_age = mean(z$age), share_20s = mean(z$age <= 29),
                    mean_education = mean(z$education), share_university = mean(z$university), mean_income = mean(z$income))
    for (v in c("region", "employment", "party")) {
      share <- prop.table(table(z[[v]]))
      r[paste(v, names(share), sep = "_")] <- as.list(share)
    }
    r
  }))
}

# Table S5: distribution of ideological self-placement
ideology_distribution <- function(young) {
  labels <- c("Strongly liberal (0-2)", "Liberal (3-4)", "Moderate (5)", "Conservative (6-7)", "Strongly conservative (8-10)")
  group <- cut(young$ideology, c(-1, 2, 4, 5, 7, 10), labels)
  out <- as.data.frame(table(year = young$year, sex = young$sex, category = group), responseName = "count")
  out$percent <- 100 * out$count / ave(out$count, out$year, out$sex, FUN = sum)
  out[order(out$year, out$sex), ]
}

# Table 3, Figure 1, Tables S4 and S6: gender gaps and their changes
gap_table <- function(data, outcomes) {
  rows <- list()
  for (v in outcomes) {
    z <- data[!is.na(data[[v]]), ]
    years <- sort(unique(z$year))
    pairs <- lapply(seq_len(length(years) - 1), function(k) years[k:(k + 1)])
    if (length(years) > 2) pairs[[length(pairs) + 1]] <- c(years[1], years[length(years)])
    for (name in names(ESTIMATORS)) {
      covariates <- ESTIMATORS[[name]][[1]]
      weight <- ESTIMATORS[[name]][[2]]
      m <- fit(paste0(v, " ~ 0 + cell", covariates), z, weight)
      w <- if (is.null(weight)) rep(1, nrow(z)) else z[[weight]]
      xbar <- colSums(model.matrix(m) * w) / sum(w)
      is_cell <- startsWith(names(xbar), "cell")
      X <- function(year, sex) {   # wave-by-gender cell, covariates at their sample means
        x <- ifelse(is_cell, 0, xbar)
        x[names(xbar) == paste0("cell", year, " ", sex)] <- 1
        x
      }
      add <- function(label, kind, vector) {
        c <- contrast(m, vector)
        rows[[length(rows) + 1]] <<- cbind(outcome = v, estimator = name, contrast = label, kind = kind, n = nobs(m), c, mde80 = MDE * c$se)
      }
      for (y in years) {
        add(paste(y, "women"), "level", X(y, "Women"))
        add(paste(y, "men"), "level", X(y, "Men"))
        add(paste(y, "gap"), "gap", X(y, "Men") - X(y, "Women"))
      }
      for (p in pairs) {
        a <- p[1]; b <- p[2]
        add(paste(b, "minus", a, "women"), "change", X(b, "Women") - X(a, "Women"))
        add(paste(b, "minus", a, "men"), "change", X(b, "Men") - X(a, "Men"))
        add(paste(b, "minus", a, "gap"), "gap change", X(b, "Men") - X(b, "Women") - X(a, "Men") + X(a, "Women"))
      }
    }
  }
  bind(rows)
}

# Table 4, Table S8: adults aged 20-39 compared with adults aged 40 and over
age_contrasts <- function(adult) {
  rows <- list()
  add <- function(...) rows[[length(rows) + 1]] <<- cbind(...)
  for (y in YEARS) {
    for (sex in c("Men", "Women")) {
      z <- adult[adult$year == y & adult$sex == sex, ]
      for (a in list(c("Unadjusted", "hostility ~ young"), c("Region and education", "hostility ~ young + region + education"))) {
        m <- fit(a[2], z)
        add(quantity = "Hostility level", year = y, sex = sex, adjustment = a[1], n = nobs(m), contrast(m, pick(m, "young")))
      }
      for (spec in c("Demographic", "Full")) {
        m <- fit(paste("conservative ~ young * hostility_c +", SPECS[[spec]]), z)
        add(quantity = "Hostility slope", year = y, sex = sex, adjustment = spec, n = nobs(m), contrast(m, pick(m, "young:hostility_c")))
      }
    }
    m <- fit("hostility ~ young * male", adult[adult$year == y, ])
    add(quantity = "Hostility level", year = y, sex = "Women minus men", adjustment = "Unadjusted", n = nobs(m), contrast(m, -pick(m, "young:male")))
  }
  bind(rows)
}

# Table S7: coefficient estimates, full specification
coefficients_table <- function(complete) {
  bind(lapply(YEARS, function(y) {
    m <- fit(paste("conservative ~ male * hostility_c +", FULL), complete[complete$year == y, ])
    b <- coef(m); se <- sqrt(diag(m$V))
    data.frame(year = y, term = names(b), estimate = b, se = se, p = 2 * pnorm(-abs(b / se)), low = b - qnorm(.975) * se,
               high = b + qnorm(.975) * se, n = nobs(m), r_squared = summary(m)$r.squared, row.names = NULL)
  }))
}

# Figure 3, Table S8: hostility slopes within each gender
slope_table <- function(complete, analysis, dv = "conservative", extra = "", weight = NULL, years = YEARS) {
  rows <- list()
  for (y in years) {
    z <- complete[complete$year == y, ]
    for (spec in names(SPECS)) {
      m <- fit(paste0(dv, " ~ male * hostility_c + ", SPECS[[spec]], extra), z, weight)
      for (group in names(SLOPES))
        rows[[length(rows) + 1]] <- cbind(analysis = analysis, outcome = dv, year = y, specification = spec, group = group, n = nobs(m),
                                          contrast(m, pick(m, SLOPES[[group]])))
    }
  }
  bind(rows)
}

# Joint test that the slopes of men and women are equal in every wave
joint_tests <- function(slopes) {
  g <- slopes[slopes$group == "Men minus women", ]
  key <- paste(g$analysis, g$specification)
  bind(lapply(unique(key), function(k) {
    z <- g[key == k, ]
    chi2 <- sum((z$estimate / z$se)^2)
    data.frame(analysis = z$analysis[1], outcome = z$outcome[1], specification = z$specification[1], chi2 = chi2, df = nrow(z),
               p = pchisq(chi2, nrow(z), lower.tail = FALSE))
  }))
}

# Linkage section: share of the warmth gap linked to men's higher hostility, and the spread of hostility
hostility_component <- function(complete) {
  rows <- list(); spread <- list()
  for (y in YEARS) {
    z <- complete[complete$year == y, ]
    men <- z[z$male == 1, ]; women <- z[z$male == 0, ]
    hostility_gap <- mean(men$hostility) - mean(women$hostility)
    warmth_gap <- mean(men$conservative) - mean(women$conservative)
    for (spec in c("Demographic", "Full")) {
      m <- fit(paste("conservative ~ male * hostility_c +", SPECS[[spec]]), z)
      c <- contrast(m, pick(m, SLOPES$Men) * hostility_gap)
      rows[[length(rows) + 1]] <- cbind(year = y, specification = spec, hostility_gap = hostility_gap, warmth_gap = warmth_gap, n = nobs(m),
                                        c, share_of_warmth_gap = c$estimate / warmth_gap)
    }
    for (sex in c("Men", "Women")) {
      h <- z$hostility[z$sex == sex]
      spread[[length(spread) + 1]] <- data.frame(year = y, sex = sex, n = length(h), mean = mean(h), sd = sd(h), share_at_maximum = mean(h == 5))
    }
  }
  list(component = bind(rows), spread = bind(spread))
}

# Table S9: slopes by party attachment and by education, waves pooled
party_slopes <- function(young) {
  controls <- "factor(year) + age + region + education + income + employment"
  rows <- list()
  add <- function(...) rows[[length(rows) + 1]] <<- cbind(...)
  for (sex in c("Women", "Men")) {
    z <- young[young$sex == sex, ]
    for (g in list(list("Nonpartisans", z[z$independent == 1, ], paste("conservative ~ hostility +", controls)),
                   list("Partisans", z[z$independent == 0, ], paste("conservative ~ hostility + party +", controls)),
                   list("All", z, paste("conservative ~ hostility + party +", controls)))) {
      m <- fit(g[[3]], g[[2]])
      add(sex = sex, group = g[[1]], n = nobs(m), contrast(m, pick(m, "hostility")))
    }
    m <- fit(paste("conservative ~ hostility_c + hostility_c:independent + party +", controls), z)
    add(sex = sex, group = "Nonpartisans minus partisans", n = nobs(m), contrast(m, pick(m, "hostility_c:independent")))
    m <- fit(paste("conservative ~ hostility_c * university +", sub(" + education", "", controls, fixed = TRUE)), z)
    for (g in list(c("Without university education", "hostility_c"), c("With university education", "hostility_c", "hostility_c:university"),
                   c("University minus non-university", "hostility_c:university")))
      add(sex = sex, group = g[1], n = nobs(m), contrast(m, pick(m, g[-1])))
  }
  bind(rows)
}

# Checks cited in the text: respondents aged 18-19 included; separate models by gender
checks <- function(d, complete) {
  rows <- list()
  add <- function(...) rows[[length(rows) + 1]] <<- cbind(...)
  for (y in YEARS) {
    m <- fit(paste("conservative ~ male + hostility +", FULL), d[d$year == y & d$age >= 18 & d$age <= 39, ])
    add(year = y, check = "Ages 18-39, full specification", n = nobs(m), contrast(m, pick(m, "hostility")))
    for (sex in c("Men", "Women")) {
      m <- fit(paste("conservative ~ hostility +", FULL), complete[complete$year == y & complete$sex == sex, ])
      add(year = y, check = paste(sex, "only, full specification"), n = nobs(m), contrast(m, pick(m, "hostility")))
    }
  }
  bind(rows)
}

# Measures section: measurement invariance of the hostility index
invariance <- function(young) {
  sets <- list(`Young men vs young women` = list(young, young$sex),
               `Eight gender-by-wave groups` = list(young, young$cell),
               `Four waves, women` = list(young[young$sex == "Women", ], young$year[young$sex == "Women"]),
               `Four waves, men` = list(young[young$sex == "Men", ], young$year[young$sex == "Men"]))
  rows <- list()
  for (label in names(sets)) {
    z <- sets[[label]][[1]]
    z$g <- as.character(sets[[label]][[2]])
    cfi <- NA
    for (level in list(list("configural", character(0)), list("metric", "loadings"), list("scalar", c("loadings", "intercepts")))) {
      f <- fitMeasures(cfa("H =~ hostile1 + hostile2 + hostile3", z, group = "g", meanstructure = TRUE, group.equal = level[[2]]),
                       c("chisq", "df", "cfi", "rmsea"))
      rows[[length(rows) + 1]] <- data.frame(comparison = label, level = level[[1]], chi2 = f[["chisq"]], df = f[["df"]], cfi = f[["cfi"]],
                                             rmsea = f[["rmsea"]], delta_cfi = f[["cfi"]] - cfi, n = nrow(z), groups = length(unique(z$g)))
      cfi <- f[["cfi"]]
    }
  }
  bind(rows)
}


dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
d <- load_data()
adult <- d[d$age >= 20, ]
young <- adult[adult$young == 1, ]
young$weight <- raking_weights(young)
complete <- young[!is.na(young$ideology), ]   # ideology is the only variable with missing values
recent <- young[young$year >= 2025, ]

slopes <- rbind(slope_table(complete, "Main"),
                slope_table(complete, "Employment controlled", extra = " + employment"),
                slope_table(complete, "Raking weighted", weight = "weight"),
                slope_table(complete, "Reform Party warmth", dv = "reform", years = c(2025, 2026)),
                slope_table(complete, "Higher right-party rating", dv = "higher_right", years = c(2025, 2026)))
linkage <- hostility_component(complete)
tables <- list(
  table2_samples = samples(d),
  table3_gaps = gap_table(young, c("ideology", "conservative", "democratic", "hostility")),
  table4_age_contrasts = age_contrasts(adult),
  figure2_means_by_age = means(adult, c("year", "age_group", "sex"), c("hostility", "democratic", "conservative")),
  tableS3_means = means(young, c("year", "sex"), c("ideology", "extremity", "hostility", "conservative", "democratic", "reform")),
  tableS3_composition = composition(young),
  tableS4_gaps_by_age = bind(lapply(AGE_GROUPS[1:2], function(a)
    cbind(gap_table(young[young$age_group == a, ], c("ideology", "conservative", "hostility")), age_group = a))),
  tableS5_ideology_distribution = ideology_distribution(young),
  tableS6_right_party_gaps = gap_table(recent, c("conservative", "reform", "higher_right")),
  tableS7_coefficients = coefficients_table(complete),
  tableS8_slopes = slopes,
  tableS8_joint_tests = joint_tests(slopes),
  tableS9_party_slopes = party_slopes(young),
  text_hostility_component = linkage$component,
  text_hostility_spread = linkage$spread,
  text_checks = checks(d, complete),
  text_invariance = invariance(young)
)
for (name in names(tables)) write.csv(tables[[name]], file.path(OUT, paste0(name, ".csv")), row.names = FALSE)
cat("Done:", OUT, "\n")
