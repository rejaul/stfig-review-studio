# Independent R {pharmaverse} reference implementation of the 6 STF-IG displays
# (Tier 1 concordance).  Written separately from the Python engine; shares only
# the documented derivation rules (see tables_stfig.py docstring).
#
#   Demographics:    cards::ard_continuous / cards::ard_categorical
#   Incidence:       dplyr subject-level counts
#   RD 95% CI:       ratesci::scoreci(contrast = "RD", skew = FALSE, bcf = TRUE)  (Miettinen-Nurminen)
#   EAIR CI:         stats::poisson.test (exact)
#   eDISH:           dplyr peaks of AVAL/ANRHI
#
# Usage: Rscript validation/r_reference/stfig_reference.R <project_root>
suppressPackageStartupMessages({
  library(dplyr); library(cards); library(ratesci); library(jsonlite)
})
args <- commandArgs(trailingOnly = TRUE)
root <- if (length(args)) args[1] else "."
dd <- file.path(root, "data", "cdisc_pilot")
rd_csv <- function(f) read.csv(file.path(dd, f), stringsAsFactors = FALSE, na.strings = c("", "NA"))
adsl <- rd_csv("adsl.csv"); adae <- rd_csv("adae.csv"); adlb <- rd_csv("adlb.csv")
official <- file.path(root, "data", "ocmq_dictionary", "fda_ocmq_v4_1.xlsx")
if (file.exists(official)) {
  # independent parse of the FDA workbook (readxl), not the Python parser's output
  cl <- readxl::read_excel(official, sheet = "Consolidated List")
  terms <- data.frame(ocmq_name = trimws(cl$OCMQ), category = trimws(cl$`Final Classification`), pt = cl$Term,
                      stringsAsFactors = FALSE)
  terms <- terms[terms$category %in% c("Narrow", "Broad"), ]          # 'Algorithmic only' never in Narrow/Broad
  hs <- readxl::read_excel(official, sheet = "Hypersensitivity")
  hs_cat <- setNames(substr(trimws(hs$`Algorithmic Category`), 1, 1), toupper(trimws(hs[[1]])))
  algos <- data.frame(ocmq_name = c("Hypersensitivity", "Hypoglycemia"), kind = c("category_pairs", "hypoglycemia"))
  cmt <- readxl::read_excel(official, sheet = "OCMQ Comments")
  htxt <- cmt$`ALGORITHM CRITERIA`[trimws(cmt$`OCMQ NAME`) == "Hypoglycemia"]
  body <- sub(".*Supplemental Terms\\s*[^A-Za-z]+", "", htxt)
  body <- sub("[.]\\s*$", "", gsub("\n", " ", body))
  supp <- toupper(trimws(unlist(strsplit(body, ",\\s*(and\\s+)?"))))
  supp <- toupper(trimws(sub("^and\\s+", "", supp, ignore.case = TRUE)))
  stopifnot(length(supp) == 22)
  OCMQ_SOURCE <- "FDA OCMQ v4.1"
} else {
  dict <- fromJSON(file.path(root, "data", "ocmq_dictionary", "demo_ocmq_pilot.json"))
  terms <- dict$terms; algos <- dict$algorithms; algos$kind <- "simple"
  OCMQ_SOURCE <- "DEMO"
}
CTRL <- "Placebo"; ALPHA <- 0.05
out <- list()
emit <- function(config, display, analysis, g1, vlev, g2, stat_name, stat) {
  out[[length(out) + 1]] <<- data.frame(config_id = config, display_id = display, analysis_id = analysis,
    group1_level = as.character(g1), variable_level = ifelse(is.na(vlev), NA, as.character(vlev)),
    group2_level = ifelse(is.na(g2), NA, as.character(g2)), stat_name = stat_name, stat = as.numeric(stat))
}

pop_of <- function(flt = NULL) {
  p <- adsl %>% filter(SAFFL == "Y") %>% mutate(AGEGR65 = ifelse(AGE >= 65, ">=65", "<65"))
  if (!is.null(flt)) p <- flt(p)
  p
}
arms_of <- function(p) c(CTRL, setdiff(sort(unique(p$TRT01A)), CTRL))

teae <- function(p, window) {
  ae <- adae %>% select(-any_of(c("TRT01A", "TRTSDT", "TRTEDT", "TRTDURD"))) %>%
    inner_join(p %>% select(USUBJID, TRT01A, TRTSDT, TRTEDT, TRTDURD), by = "USUBJID")
  if (is.null(window)) return(ae %>% filter(!is.na(TRTEMFL) & TRTEMFL == "Y"))
  ae %>% filter(!is.na(ASTDT), !is.na(TRTSDT), !is.na(TRTEDT),
                as.Date(ASTDT) >= as.Date(TRTSDT), as.Date(ASTDT) <= as.Date(TRTEDT) + window)
}

incidence <- function(config, display, analysis, vlev, subj, p, arms, g2 = NA) {
  cnt <- list()
  for (a in arms) {
    ids <- p$USUBJID[p$TRT01A == a]; N <- length(ids); n <- sum(ids %in% subj)
    emit(config, display, analysis, a, vlev, g2, "n", n)
    emit(config, display, analysis, a, vlev, g2, "N", N)
    emit(config, display, analysis, a, vlev, g2, "p", if (N > 0) n / N else NA)
    cnt[[a]] <- c(n, N)
  }
  for (a in arms[-1]) {
    x1 <- cnt[[a]][1]; n1 <- cnt[[a]][2]; x0 <- cnt[[CTRL]][1]; n0 <- cnt[[CTRL]][2]
    if (n1 == 0 || n0 == 0) next
    est <- scoreci(x1, n1, x0, n0, contrast = "RD", skew = FALSE, bcf = TRUE, level = 1 - ALPHA, precis = 12)$estimates
    cmp <- paste(a, "vs", CTRL)
    emit(config, display, analysis, cmp, vlev, g2, "risk_diff", x1 / n1 - x0 / n0)
    emit(config, display, analysis, cmp, vlev, g2, "rd_ci_low", est[, "lower"])
    emit(config, display, analysis, cmp, vlev, g2, "rd_ci_high", est[, "upper"])
  }
}

# ---- (1) Demographics -------------------------------------------------------
demo <- function(config) {
  p <- pop_of(); arms <- arms_of(p)
  pt <- bind_rows(p, p %>% mutate(TRT01A = "Total"))
  cont <- ard_continuous(pt, by = TRT01A, variables = AGE)
  cd <- as.data.frame(cont)
  for (i in seq_len(nrow(cd))) emit(config, "STFIG_DEMO", "DEMO_AGE", cd$group1_level[[i]], NA, NA, cd$stat_name[i], cd$stat[[i]])
  for (v in c("AGEGR65", "SEX", "RACE", "ETHNIC", "EOSSTT")) {
    if (!v %in% names(pt)) next
    cat_ard <- as.data.frame(ard_categorical(pt, by = TRT01A, variables = all_of(v)))
    cat_ard <- cat_ard[cat_ard$stat_name %in% c("n", "N", "p"), ]
    for (i in seq_len(nrow(cat_ard)))
      emit(config, "STFIG_DEMO", paste0("DEMO_", v), cat_ard$group1_level[[i]], cat_ard$variable_level[[i]], NA,
           cat_ard$stat_name[i], cat_ard$stat[[i]])
  }
}

# ---- (2) AE overview --------------------------------------------------------
ae_overview <- function(config, window = NULL, flt = NULL) {
  p <- pop_of(flt); arms <- arms_of(p); ae <- teae(p, window)
  cats <- list(ANY = rep(TRUE, nrow(ae)),
               SER = !is.na(ae$AESER) & ae$AESER == "Y",
               REL = !is.na(ae$AEREL) & toupper(ae$AEREL) %in% c("POSSIBLE", "PROBABLE", "RELATED", "Y"),
               SEV = !is.na(ae$AESEV) & toupper(ae$AESEV) == "SEVERE",
               DISC = !is.na(ae$AEACN) & toupper(ae$AEACN) == "DRUG WITHDRAWN",
               DTH = !is.na(ae$AESDTH) & ae$AESDTH == "Y")
  for (k in names(cats)) incidence(config, "STFIG_AE_OVERVIEW", paste0("AEOV_", k), k, unique(ae$USUBJID[cats[[k]]]), p, arms)
  first <- ae %>% group_by(USUBJID) %>% summarise(onset = min(as.Date(ASTDT)), .groups = "drop")
  for (a in arms) {
    d <- p %>% filter(TRT01A == a, !is.na(TRTDURD)) %>% left_join(first, by = "USUBJID") %>%
      mutate(dto = as.numeric(onset - as.Date(TRTSDT)) + 1,
             t = ifelse(!is.na(onset), pmax(pmin(dto, TRTDURD), 1), TRTDURD))
    ev <- sum(!is.na(d$onset)); py <- sum(d$t) / 365.25
    ci <- poisson.test(ev, py, conf.level = 1 - ALPHA)$conf.int * 100
    emit(config, "STFIG_AE_OVERVIEW", "AEOV_EAIR", a, "ANY", NA, "n_events", ev)
    emit(config, "STFIG_AE_OVERVIEW", "AEOV_EAIR", a, "ANY", NA, "person_years", py)
    emit(config, "STFIG_AE_OVERVIEW", "AEOV_EAIR", a, "ANY", NA, "eair", ev / py * 100)
    emit(config, "STFIG_AE_OVERVIEW", "AEOV_EAIR", a, "ANY", NA, "eair_ci_low", ci[1])
    emit(config, "STFIG_AE_OVERVIEW", "AEOV_EAIR", a, "ANY", NA, "eair_ci_high", ci[2])
  }
}

# ---- (3)/(4) OCMQ table (forest uses identical statistics) ---------------------
post_baseline <- function(lb) lb %>% filter(is.na(DTYPE), !is.na(ADY), ADY >= 1)
ocmq <- function(config, display) {
  p <- pop_of(); arms <- arms_of(p); ae <- teae(p, NULL)
  ae$PT <- toupper(trimws(ae$AEDECOD))
  lb <- post_baseline(adlb %>% filter(USUBJID %in% p$USUBJID))
  for (nm in sort(unique(terms$ocmq_name), method = "radix")) {
    narrow <- toupper(trimws(terms$pt[terms$ocmq_name == nm & terms$category == "Narrow"]))
    broad <- toupper(trimws(terms$pt[terms$ocmq_name == nm]))
    incidence(config, display, "OCMQ_NARROW", nm, unique(ae$USUBJID[ae$PT %in% narrow]), p, arms, "Narrow")
    incidence(config, display, "OCMQ_BROAD", nm, unique(ae$USUBJID[ae$PT %in% broad]), p, arms, "Broad")
    if (nm %in% algos$ocmq_name && algos$kind[algos$ocmq_name == nm] == "category_pairs") {
      hits <- unique(ae$USUBJID[ae$PT %in% narrow])
      ae2 <- ae; ae2$CAT <- unname(hs_cat[ae2$PT]); ae2$DT <- as.Date(ae2$ASTDT)
      ae2 <- ae2[!is.na(ae2$CAT) & ae2$CAT %in% c("B", "C", "D") & !is.na(ae2$DT), ]
      for (u in setdiff(unique(ae2$USUBJID), hits)) {
        g <- ae2[ae2$USUBJID == u, ]
        for (pr in list(c("B", "C"), c("B", "D"), c("C", "D"))) {
          d1 <- g$DT[g$CAT == pr[1]]; d2 <- g$DT[g$CAT == pr[2]]
          if (length(d1) && length(d2) && min(abs(outer(as.numeric(d1), as.numeric(d2), "-"))) <= 7) { hits <- c(hits, u); break }
        }
      }
      incidence(config, display, "OCMQ_ALGORITHMIC", nm, unique(hits), p, arms, "Algorithmic")
    } else if (nm %in% algos$ocmq_name && algos$kind[algos$ocmq_name == nm] == "hypoglycemia") {
      hits <- unique(ae$USUBJID[ae$PT %in% narrow])
      trig <- union(setdiff(broad, narrow), supp)
      a3 <- ae[ae$PT %in% trig, c("USUBJID", "ASTDT")]
      g <- lb[lb$PARAMCD == "GLUC", ]
      mgdl <- ifelse(grepl("mmol", g$PARAM, ignore.case = TRUE), g$AVAL * 18.016, g$AVAL)
      hits <- union(hits, g$USUBJID[!is.na(mgdl) & mgdl < 54])
      low <- g[!is.na(mgdl) & mgdl < 70, c("USUBJID", "ADT")]
      for (u in unique(a3$USUBJID)) {
        da <- as.Date(a3$ASTDT[a3$USUBJID == u]); dl <- as.Date(low$ADT[low$USUBJID == u])
        if (!length(dl)) next
        if (min(abs(outer(as.numeric(da), as.numeric(dl), "-"))) <= 7 || (length(da) >= 2 && length(dl) >= 2)) hits <- union(hits, u)
      }
      incidence(config, display, "OCMQ_ALGORITHMIC", nm, unique(hits), p, arms, "Algorithmic")
    } else if (nm %in% algos$ocmq_name) {
      k <- which(algos$ocmq_name == nm)
      hits <- unique(ae$USUBJID[ae$PT %in% narrow])
      bo <- setdiff(broad, narrow)
      nb <- ae %>% filter(PT %in% bo) %>% group_by(USUBJID) %>% summarise(k = n_distinct(PT), .groups = "drop")
      hits <- union(hits, nb$USUBJID[nb$k >= algos$min_broad_terms[k]])
      crit <- algos$lab_criteria[[k]]
      if (is.data.frame(crit) && nrow(crit)) for (j in seq_len(nrow(crit))) {
        pk <- lb %>% filter(PARAMCD == crit$paramcd[j]) %>% group_by(USUBJID) %>%
          summarise(mx = max(AVAL / ANRHI, na.rm = TRUE), .groups = "drop")
        hits <- union(hits, pk$USUBJID[pk$mx >= crit$xuln_ge[j]])
      }
      incidence(config, display, "OCMQ_ALGORITHMIC", nm, hits, p, arms, "Algorithmic")
    }
  }
}

# ---- (5) eDISH ----------------------------------------------------------------
edish <- function(config) {
  p <- pop_of(); arms <- arms_of(p)
  pk <- post_baseline(adlb %>% filter(PARAMCD %in% c("ALT", "AST", "BILI"), USUBJID %in% p$USUBJID)) %>%
    mutate(x = AVAL / ANRHI) %>% filter(!is.na(x)) %>%
    group_by(USUBJID, PARAMCD) %>% summarise(mx = max(x), .groups = "drop") %>%
    tidyr::pivot_wider(names_from = PARAMCD, values_from = mx)
  pk <- pk %>% mutate(X = pmax(ALT, AST, na.rm = TRUE), Y = BILI) %>% filter(!is.na(X), !is.na(Y)) %>%
    inner_join(p %>% select(USUBJID, TRT01A), by = "USUBJID") %>%
    mutate(Q = case_when(X >= 3 & Y >= 2 ~ "Potential Hy's Law", X >= 3 ~ "Temple's Corollary",
                         Y >= 2 ~ "Hyperbilirubinemia", TRUE ~ "Normal/Near-normal"))
  for (a in arms) {
    s <- pk %>% filter(TRT01A == a); N <- nrow(s)
    emit(config, "STFIG_EDISH", "EDISH_BIGN", a, NA, NA, "N", N)
    for (q in c("Potential Hy's Law", "Temple's Corollary", "Hyperbilirubinemia", "Normal/Near-normal")) {
      n <- sum(s$Q == q)
      emit(config, "STFIG_EDISH", "EDISH_QUAD", a, q, NA, "n", n)
      emit(config, "STFIG_EDISH", "EDISH_QUAD", a, q, NA, "N", N)
      emit(config, "STFIG_EDISH", "EDISH_QUAD", a, q, NA, "p", if (N > 0) n / N else NA)
    }
  }
}

# ---- (6) Subgroups --------------------------------------------------------------
subgroup <- function(config) {
  p <- pop_of(); arms <- arms_of(p); ae <- teae(p, NULL)
  any_s <- unique(ae$USUBJID); ser_s <- unique(ae$USUBJID[!is.na(ae$AESER) & ae$AESER == "Y"])
  for (v in c("AGEGR65", "SEX", "RACE")) for (lev in sort(unique(na.omit(p[[v]])))) {
    sp <- p[!is.na(p[[v]]) & p[[v]] == lev, ]
    incidence(config, "STFIG_SUBGROUP", "SUBG_ANY", "ANY", any_s, sp, arms, lev)
    incidence(config, "STFIG_SUBGROUP", "SUBG_SER", "SER", ser_s, sp, arms, lev)
  }
}

demo("C1_DEMO")
ae_overview("C2_AEOV_TRTEMFL")
ae_overview("C3_AEOV_W28", 28)
ae_overview("C4_AEOV_W30", 30)
ae_overview("C5_AEOV_W42", 42)
ae_overview("C6_AEOV_F65_W30", 30, function(p) p %>% filter(SEX == "F", AGE >= 65))
ocmq("C7_OCMQ_BOTH_ALG", "STFIG_OCMQ")
ocmq("C8_FOREST_BOTH_ALG", "STFIG_FOREST")
edish("C9_EDISH")
subgroup("C10_SUBGROUP")

res <- do.call(rbind, out)
dir.create(file.path(root, "validation", "reference_outputs"), showWarnings = FALSE, recursive = TRUE)
write.csv(res, file.path(root, "validation", "reference_outputs", "r_pharmaverse_reference_ard.csv"), row.names = FALSE)
writeLines(c(paste("OCMQ dictionary:", OCMQ_SOURCE), paste0("R ", R.version$major, ".", R.version$minor),
             paste("cards", packageVersion("cards")), paste("ratesci", packageVersion("ratesci")),
             paste("dplyr", packageVersion("dplyr")), paste("pharmaverseadam", packageVersion("pharmaverseadam"))),
           file.path(root, "validation", "reference_outputs", "r_session_versions.txt"))
cat("Reference ARD rows:", nrow(res), "\n")
