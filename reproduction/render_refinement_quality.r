# Render the four receipt-bound plots for Supplementary Fig. 4.
args <- commandArgs(trailingOnly = TRUE)
paper_layout <- "--paper-layout" %in% args
if (paper_layout) args <- args[args != "--paper-layout"]
if (!length(args) %in% c(2L, 3L)) {
  stop("Usage: Rscript render_refinement_panels.r plot_inputs new_output_directory [fig3b-g_render_receipt]")
}
suppressPackageStartupMessages(library(ggplot2))

input <- args[1]
output <- args[2]
if (file.exists(output)) stop("Output already exists")
receipt_path <- file.path(input, "receipt.json")
receipt <- jsonlite::fromJSON(receipt_path)
file_hash <- function(path) digest::digest(file = path, algo = "sha256")
cohort_hash <- receipt$source_cohort_receipt_sha256
if (length(args) == 3L) {
  main_receipt <- jsonlite::fromJSON(args[3])
  if (length(cohort_hash) != 1L || !grepl("^[0-9a-f]{64}$", cohort_hash) ||
      !identical(cohort_hash, main_receipt$cohort_summary_receipt_sha256)) {
    stop("Extended and main Fig. 3 panels require the same completed refinement summary")
  }
}
read_panel <- function(filename) {
  path <- file.path(input, filename)
  record <- receipt$tables[[filename]]
  stopifnot(identical(file_hash(path), record$sha256))
  panel <- read.csv(path)
  stopifnot(nrow(panel) == record$rows, !anyDuplicated(panel$bin), all(nzchar(panel$bin)))
  panel
}
mq <- read_panel("mq_stats.csv")
lq <- read_panel("lq_stats.csv")
threshold <- read_panel("all_updated.csv")
reduction <- read_panel("merged_data.csv")
success <- rbind(mq[mq$refined_stats != 0L, ], lq[lq$refined_stats != 0L, ])
stopifnot(!anyDuplicated(c(mq$bin, lq$bin)), all(mq$refined_stats %in% c(0L, 1L)),
          all(lq$refined_stats %in% c(0L, 1L, 2L)), setequal(success$bin, threshold$bin),
          setequal(success$bin, reduction$bin), all(is.finite(c(mq$original_quality, lq$original_quality))),
          all(threshold$threshold > 0 & threshold$threshold < 1), all(is.finite(reduction$Reduced_ratio)))
stopifnot(all(abs(success$original_quality[match(threshold$bin, success$bin)] -
                    threshold$original_quality) <= 1e-14),
          all(abs(success$original_quality[match(reduction$bin, success$bin)] -
                    reduction$original_quality_score) <= 1e-14))

score_label <- expression("Initial MAG quality score"~"("*completeness - 5 %*% contamination*")")
palette <- c("0" = "#E7872B", "1" = "#F0CF7F", "2" = "#94C47D")
outcome_labels <- c("0" = "No solution", "1" = "Refined to HQ", "2" = "Refined to MQ")
base <- theme_bw(base_size = 10) +
  theme(panel.grid.minor = element_blank(), plot.title = element_text(hjust = 0.5),
        axis.text = element_text(colour = "black"), legend.position = "none")

box_panel <- function(data, grade, levels) {
  data$outcome <- factor(data$refined_stats, levels = levels)
  ggplot(data, aes(outcome, original_quality, fill = outcome)) +
    geom_boxplot(width = 0.52, alpha = 0.8, linewidth = 0.35, outlier.size = 1.35) +
    scale_fill_manual(values = palette) +
    scale_x_discrete(drop = FALSE, labels = outcome_labels) +
    labs(title = paste(grade, "MAG refinement"), x = NULL, y = score_label) +
    base
}

regression_panel <- function(data, x, y, colour, title, x_label) {
  names(data)[match(c(x, y), names(data))] <- c("predictor", "score")
  plot <- ggplot(data, aes(predictor, score)) +
    geom_point(colour = colour, size = 1.55, alpha = 0.6) +
    labs(title = title, x = x_label, y = score_label) +
    base
  if (nrow(data) > 2L && length(unique(data$predictor)) > 1L) {
    fit <- lm(score ~ predictor, data)
    plot <- plot + geom_smooth(method = "lm", formula = y ~ x, se = TRUE,
                               colour = "indianred", linewidth = 0.8)
    coefficients <- data.frame(n = nrow(data), intercept = unname(coef(fit)[1]),
                               slope = unname(coef(fit)[2]), r_squared = summary(fit)$r.squared)
  } else {
    coefficients <- data.frame(n = nrow(data), intercept = NA_real_, slope = NA_real_, r_squared = NA_real_)
  }
  list(plot = plot, coefficients = coefficients)
}

c_panel <- regression_panel(threshold, "threshold", "original_quality", "#C43E96",
                            "Successful refinement threshold", "Refinement threshold")
d_panel <- regression_panel(reduction, "Reduced_ratio", "original_quality_score", "#335A30",
                            "Successful MAG size reduction", "MAG file-size reduction ratio")
panels <- list(a = box_panel(mq, "MQ", c("0", "1")),
               b = box_panel(lq, "LQ", c("0", "2", "1")),
               c = c_panel$plot, d = d_panel$plot)

if (paper_layout) {
  paper_style <- theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 10),
                       axis.title = element_text(face = "bold"),
                       axis.text = element_text(face = "bold", colour = "black"))
  panels <- lapply(panels, function(plot) {
    plot + paper_style + labs(y = "MAG Quality Score\n(completeness - 5×contamination)")
  })
  panels$a <- panels$a + scale_x_discrete(drop = FALSE, labels = c("0" = "NO SOLUTION", "1" = "Refined to HQ"))
  panels$b <- panels$b + scale_x_discrete(drop = FALSE, labels = c("0" = "NO SOLUTION", "1" = "Refined to HQ",
                                                                   "2" = "Refined to MQ"))
  panels$c <- panels$c + labs(title = "Successful refinement threshold vs. initial MAG quality score",
                             x = "Threshold")
  panels$d <- panels$d + labs(title = "Successful MAG size reduction vs. initial MAG quality score",
                             x = "MAG size reduction ratio")
}

if (!dir.create(output)) stop("Could not create output directory")
for (panel in names(panels)) {
  height <- if (paper_layout && panel %in% c("c", "d")) 4.85 else 4.2
  width <- if (paper_layout && panel %in% c("c", "d")) 6.05 else 5.1
  ggsave(file.path(output, paste0("SupplementaryFig4", panel, ".pdf")), panels[[panel]],
         device = "pdf", width = width, height = height)
}
write.csv(rbind(cbind(panel = "c", c_panel$coefficients), cbind(panel = "d", d_panel$coefficients)),
          file.path(output, "fit_coefficients.csv"), row.names = FALSE)
if (!is.null(cohort_hash)) {
  filenames <- c(paste0("SupplementaryFig4", names(panels), ".pdf"), "fit_coefficients.csv")
  paths <- setNames(file.path(output, filenames), filenames)
  inputs <- list(plot_tables = file_hash(receipt_path))
  if (length(args) == 3L) inputs$main_figure_render <- file_hash(args[3])
  jsonlite::write_json(list(cohort_summary_receipt_sha256 = cohort_hash, inputs_sha256 = inputs,
                           outputs_sha256 = as.list(vapply(paths, file_hash, character(1)))),
                       file.path(output, "receipt.json"), auto_unbox = TRUE, pretty = TRUE)
}
