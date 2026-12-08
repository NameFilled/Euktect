# Render Fig. 4a–d from the validated abundance and annotation summaries.
args <- commandArgs(trailingOnly = TRUE)
paper_layout <- "--paper-layout" %in% args
if (paper_layout) args <- args[args != "--paper-layout"]
if (!length(args) %in% c(6L, 7L) || file.exists(args[6]) ||
    (length(args) == 7L && !args[7] %in% c("--bound-cheese", "--bound-inputs"))) {
  stop(paste("Usage: Rscript render_food_and_ibd_abundance.r",
             "FOOD_STATISTICS_DIR CHEESE_PROPORTIONS.csv CHEESE_OG_PROPORTIONS.csv",
             "IBD_STATISTICS_DIR FOOD_STYLE_DIR NEW_OUTPUT_DIR [--bound-cheese|--bound-inputs]"))
}
suppressPackageStartupMessages(library(ggplot2))
food <- read.csv(file.path(args[1], "result_all_with_subtype.csv"))
food_tests <- read.csv(file.path(args[1], "statistical_results.csv"))
cheese <- read.csv(args[2])
ogs <- read.csv(args[3])
ibd <- read.csv(file.path(args[4], "merged_result.csv"))
ibd_tests <- read.csv(file.path(args[4], "statistical_test_results.csv"))
subtypes <- read.csv(file.path(args[5], "subtype.csv"))$subtype_name
palette <- read.csv(file.path(args[5], "all_subtype_color.csv"))
bound_cheese <- length(args) == 7L
bound_inputs <- bound_cheese && args[7] == "--bound-inputs"
if (bound_cheese) {
  file_hash <- function(path) digest::digest(file = path, algo = "sha256")
  prop_path <- file.path(dirname(args[2]), "receipt.json")
  prop_receipt <- jsonlite::fromJSON(prop_path)
  og_receipt <- jsonlite::fromJSON(file.path(dirname(args[3]), "receipt.json"))
  if (is.null(prop_receipt$scoring_index_sha256) ||
      !identical(prop_receipt$output_sha256[["merged_proportions.csv"]], file_hash(args[2])) ||
      !identical(og_receipt$output_sha256[["all_key_targets_proportion.csv"]], file_hash(args[3])) ||
      !identical(og_receipt$cheese_proportions_receipt_sha256, file_hash(prop_path)) ||
      !identical(og_receipt$cohort_sha256, file_hash(args[2])) ||
      !setequal(names(og_receipt$samples), cheese$accession) ||
      prop_receipt$plot_samples != nrow(cheese) || sum(cheese$gene_num) != og_receipt$genes) {
    stop("Cheese projections and OG proportions must come from the same verified annotation cohort")
  }
}
if (bound_inputs) {
  verify_statistics <- function(directory, names, receipts, expected) {
    note <- jsonlite::fromJSON(file.path(directory, "receipt.json"))
    if (is.null(note$scoring_index_sha256) || length(note[[receipts]]) != expected ||
        any(!vapply(names, function(name) {
          identical(note$output_sha256[[name]], file_hash(file.path(directory, name)))
        }, logical(1)))) {
      stop("Abundance tables must be bound to a complete scoring index and alignment receipt set")
    }
    note$scoring_index_sha256
  }
  food_index <- verify_statistics(args[1], c("result_all_with_subtype.csv", "statistical_results.csv"),
                                  "count_receipt_sha256", 173L)
  verify_statistics(args[4], c("merged_result.csv", "statistical_test_results.csv"),
                    "alignment_receipts_sha256", 193L)
  if (!identical(food_index, prop_receipt$scoring_index_sha256)) {
    stop("Food abundance and cheese panels must use the same verified food scoring index")
  }
}
empty_cheese <- bound_cheese && !nrow(cheese)

groups <- c("Control", "UC", "CD")
if (nrow(food) != 172L || anyDuplicated(food$run_accession) ||
    !setequal(food$subtype, subtypes) || !all(subtypes %in% palette$subtype) ||
    any(!is.finite(food$Abundance) | food$Abundance < 0)) stop("Unexpected Fig. 4a sample data")
if (nrow(ibd) != 193L || anyDuplicated(ibd$accession) ||
    !identical(as.integer(table(factor(ibd$Diagnosis, levels = groups))), c(55L, 67L, 71L)) ||
    any(!is.finite(ibd$total_rel_abu) | ibd$total_rel_abu < 0)) stop("Unexpected Fig. 4d sample data")
if ((!empty_cheese && !nrow(cheese)) || anyDuplicated(cheese$accession) || any(cheese$gene_num <= 10000) ||
    any(!is.finite(cheese$base_proportion) | !is.finite(cheese$gene_proportion)) ||
    any(cheese$base_proportion < 0 | cheese$base_proportion > 1 |
        cheese$gene_proportion < 0 | cheese$gene_proportion > 1)) stop("Unexpected Fig. 4b cheese samples")
if (empty_cheese && nrow(ogs)) stop("Empty cheese cohort cannot have OG proportions")
if (!empty_cheese && (!nrow(ogs) || anyDuplicated(ogs$key_target) ||
    any(!is.finite(ogs$proportion) | ogs$proportion < 0) ||
    abs(sum(ogs$proportion) - 1) > 1e-10)) stop("Unexpected Fig. 4c annotation proportions")

brackets <- function(tests, stars, levels, y) {
  if (length(stars) != length(tests) || any(!stars %in% c("NS", "ns", "*", "**", "***"))) {
    stop("Invalid archived significance labels")
  }
  pairs <- strsplit(tests, " vs ", fixed = TRUE)
  if (any(lengths(pairs) != 2L)) stop("Invalid pairwise group format")
  positions <- t(vapply(pairs, function(pair) sort(match(pair, levels)), integer(2)))
  if (anyNA(positions) || any(positions[, 1] == positions[, 2])) stop("Invalid pairwise group")
  data.frame(xmin = positions[, 1], xmax = positions[, 2],
             y = y, text = ifelse(stars == "ns", "NS", stars))
}

add_brackets <- function(plot, tests, tick, label_gap) {
  plot +
    geom_segment(data = tests, aes(x = xmin, xend = xmax, y = y, yend = y), inherit.aes = FALSE) +
    geom_segment(data = tests, aes(x = xmin, xend = xmin, y = y, yend = y - tick), inherit.aes = FALSE) +
    geom_segment(data = tests, aes(x = xmax, xend = xmax, y = y, yend = y - tick), inherit.aes = FALSE) +
    geom_text(data = tests, aes(x = (xmin + xmax) / 2, y = y + label_gap, label = text),
              size = if (paper_layout) 3.5 else 2.8, fontface = if (paper_layout) "bold" else "plain",
              inherit.aes = FALSE)
}

if (nrow(food_tests) != 6L || nrow(ibd_tests) != 3L) stop("Expected all historical contrasts")
if (paper_layout) {
  subtypes <- c("cured_meat_before_ripening", "cured_meat_after_ripening",
                "cheese_before_ripening;rind", "cheese_after_ripening;rind",
                "cheese_before_ripening;core", "cheese_after_ripening;core",
                "brine", "sausage_after_ripening", "sausage_before_ripening",
                "rawcarcasses;meat_before_processing", "fresh_meat_after_ripening",
                "meat_batter", "raw_milk", "whey")
  if (!setequal(food$subtype, subtypes)) stop("Paper layout subtype order does not cover the food cohort")
}
food$subtype <- factor(food$subtype, levels = subtypes)
food_colours <- setNames(palette$color, palette$subtype)
a <- ggplot(food, aes(subtype, Abundance, fill = subtype)) +
  geom_violin(alpha = 0.38, linewidth = 0.2) +
  geom_boxplot(width = 0.12, outlier.shape = NA, linewidth = 0.27) +
  geom_point(aes(colour = subtype), position = position_jitter(width = 0.16, height = 0, seed = 17), size = 0.65) +
  scale_fill_manual(values = food_colours, guide = "none") +
  scale_colour_manual(values = food_colours, guide = "none") +
  scale_x_discrete(labels = function(labels) gsub("_", " ", labels, fixed = TRUE)) +
  labs(x = NULL, y = "Estimated eukaryotic abundance") + theme_bw(base_size = 9) +
  theme(axis.text.x = element_text(angle = 55, hjust = 1), panel.grid.major.x = element_blank())
levels_a <- tapply(food$Abundance, food$subtype, max)
food_marks <- brackets(food_tests$Comparison, food_tests$Significance, subtypes, 0)
span_a <- max(max(food$Abundance), 1e-6)
food_marks$y <- pmax(levels_a[food_marks$xmin], levels_a[food_marks$xmax]) + span_a * 0.05
a <- add_brackets(a, food_marks, span_a * 0.022, span_a * 0.016)

kind <- c("Base count", "Gene count")
paired <- data.frame(accession = rep(cheese$accession, 2),
                     kind = factor(rep(kind, each = nrow(cheese)), levels = kind),
                     proportion = c(cheese$base_proportion, cheese$gene_proportion))
b <- ggplot(paired, aes(kind, proportion)) +
  geom_line(aes(group = accession), colour = "grey68", linewidth = 0.3) +
  geom_boxplot(width = if (paper_layout) 0.42 else 0.35, outlier.shape = NA,
               fill = if (paper_layout) "grey68" else "white", alpha = if (paper_layout) 0.52 else 0.4) +
  geom_point(aes(colour = kind), position = position_jitter(width = 0.07, height = 0, seed = 17),
             size = if (paper_layout) 1.85 else 1.2) +
  scale_colour_manual(values = setNames(c("#E1A322", "#54B4DF"), kind), guide = "none") +
  coord_cartesian(ylim = c(0, 1)) + labs(x = "Proportion type", y = "Proportion on contigs shorter than 1000 bp") +
  theme_bw(base_size = 9)

if (empty_cheese) {
  no_samples <- ggplot() + annotate("text", x = 0, y = 0, label = "No cheese samples with >10,000 annotated genes") +
    theme_void(base_size = 9)
  b <- no_samples
  c_plot <- no_samples
  pie <- data.frame(category = character(), proportion = numeric())
} else {
  retained <- sort(unique(ogs$proportion), decreasing = TRUE)
  retained <- head(retained, 3)
  ogs$category <- ifelse(ogs$proportion %in% retained, ogs$key_target, "Other")
  pie <- aggregate(proportion ~ category, ogs, sum)
  standard <- c(Eukaryota = "#C25757", Bacteria = "#EAC322", root = "#818689", Other = "#A9D0D0")
  extra <- setdiff(pie$category, names(standard))
  pie_colours <- c(standard, setNames(grDevices::hcl.colors(length(extra), "Dark 3"), extra))
  names_by_share <- pie$category[order(-pie$proportion, pie$category)]
  pie$category <- factor(pie$category, levels = names_by_share)
  legend_text <- setNames(sprintf("%s (%.2f%%)", pie$category, 100 * pie$proportion), pie$category)
  c_plot <- ggplot(pie, aes(x = "", y = proportion, fill = category)) +
    geom_col(width = 1, colour = "white", linewidth = 0.12) +
    coord_polar(theta = "y") +
    scale_fill_manual(values = pie_colours, labels = legend_text, name = NULL) +
    labs(title = "Annotated gene eggNOG groups") + theme_void(base_size = 9)
}

ibd$Diagnosis <- factor(ibd$Diagnosis, levels = groups)
ibd_colours <- setNames(c("#4D759D", "#EAC322", "#D9534F"), groups)
d <- ggplot(ibd, aes(Diagnosis, total_rel_abu, fill = Diagnosis)) +
  geom_boxplot(width = 0.35, alpha = 0.25, outlier.shape = NA, linewidth = 0.35) +
  geom_point(aes(colour = Diagnosis), position = position_jitter(width = 0.14, height = 0, seed = 17),
             size = if (paper_layout) 1.75 else 1.25) +
  scale_fill_manual(values = ibd_colours, guide = "none") +
  scale_colour_manual(values = ibd_colours, guide = "none") +
  labs(x = NULL, y = "Estimated eukaryotic abundance") + theme_bw(base_size = 9)
span_d <- max(max(ibd$total_rel_abu), 1e-6)
ibd_marks <- brackets(ibd_tests$comparison, ibd_tests$significance, groups, 0)
ibd_marks <- ibd_marks[order(ibd_marks$xmax - ibd_marks$xmin, ibd_marks$xmin), ]
ibd_marks$y <- span_d * (1 + seq_len(nrow(ibd_marks)) * 0.065)
if (paper_layout) {
  # Place annotations within the zoom without dropping observations from the box plots.
  visible_marks <- ibd_marks
  visible_marks$y <- seq(0.070, 0.092, length.out = nrow(visible_marks))
  d <- add_brackets(d, visible_marks, 0.002, 0.003)
} else {
  d <- add_brackets(d, ibd_marks, span_d * 0.02, span_d * 0.022)
}

draw_paper_eggNOG <- function(pie, colours, categories) {
  p <- setNames(pie$proportion, pie$category)[categories]
  angles <- 2*pi*c(0, cumsum(p))
  grid::grid.newpage()
  grid::pushViewport(grid::viewport(xscale = c(0, 730), yscale = c(0, 595)))
  on.exit(grid::popViewport())
  X <- function(x) grid::unit(x, "native")
  Y <- function(y) grid::unit(595-y, "native")
  label <- function(x, y, text, size, face = "bold", just = "centre") {
    grid::grid.text(text, X(x), Y(y), just = just, gp = grid::gpar(fontsize = size, fontface = face))
  }
  radial <- function(angle, radius) c(259 + radius*sin(angle), 286 - radius*cos(angle))
  for (i in seq_along(p)) {
    theta <- seq(angles[i], angles[i+1], length.out = 360)
    grid::grid.polygon(X(c(259, 259+223*sin(theta))), Y(c(286, 286-223*cos(theta))),
                       gp = grid::gpar(fill = colours[categories[i]], col = "#D9D9D9", lwd = 0.48))
  }
  percent <- function(value) sprintf("%.2f%%", 100*value)
  label(267, 337, percent(p["Eukaryota"]), 12.5)
  # The smaller updated bacterial wedge is labelled beside the pie to leave the
  # fill visible. Both minor-sector labels are anchored to their slice middles.
  for (name in c("root", "Bacteria")) {
    i <- match(name, categories)
    point <- radial(mean(angles[i:(i+1)]), 201)
    x <- if (name == "root") 290 else 200
    grid::grid.lines(X(c(point[1], x)), Y(c(point[2], 46)), gp = grid::gpar(col = "#292929", lwd = 1.1))
    label(x, 34, percent(p[name]), 12.5)
  }
  order <- c("Bacteria", "Eukaryota", "Other", "root")
  for (i in seq_along(order)) {
    y <- 115 + 37*(i-1)
    grid::grid.rect(X(508), Y(y), X(32), X(32),
                    gp = grid::gpar(fill = colours[order[i]], col = "#D9D9D9", lwd = 0.7))
    label(535, y, c("Bacteria", "Eukaryota", "Other *", "root")[i], 12, "plain", "left")
  }
  other_note <- if (p["Other"] < 0.0005) "*Other proportion\nless than 0.05%" else
    paste("*Other proportion", percent(p["Other"]), sep = "\n")
  label(487, 492, other_note, 11, just = "left")
  label(256, 553, "Annotated gene eggNOG_OG", 13.1)
}

if (paper_layout) {
  original_axis <- theme(axis.title = element_text(face = "bold", size = 14.5),
                         axis.text = element_text(face = "bold", colour = "black", size = 14.5),
                         panel.border = element_rect(colour = "#222222", linewidth = 0.65),
                         panel.grid.minor = element_blank())
  fraction_scale <- scale_y_continuous(breaks = seq(0, 1, 0.25), labels = scales::label_number(accuracy = 0.01))
  a <- a + original_axis + fraction_scale + labs(y = NULL) +
    theme(axis.text.x = element_text(size = 16, angle = -56, hjust = 0, vjust = 0.5))
  b <- b + original_axis + fraction_scale + labs(y = NULL, x = "proportion type") +
    scale_x_discrete(labels = c("base count", "gene count"))
  d <- d + original_axis + labs(y = NULL) +
    theme(panel.grid.major.x = element_blank(), plot.margin = margin(t = 10, r = 5.5, b = 5.5, l = 5.5)) +
    scale_y_continuous(breaks = seq(0, 0.10, 0.02), labels = scales::label_number(accuracy = 0.01)) +
    coord_cartesian(ylim = c(0, 0.10), expand = c(bottom = FALSE, top = FALSE))
}
if (!dir.create(args[6])) stop("Could not create output directory")
ggsave(file.path(args[6], "Fig4a.pdf"), a, width = 10, height = if (paper_layout) 8.75 else 5.6)
ggsave(file.path(args[6], "Fig4b.pdf"), b, width = 4.8, height = 4.1)
paper_categories <- c("root", "Other", "Eukaryota", "Bacteria")
if (paper_layout && setequal(pie$category, paper_categories)) {
  grDevices::cairo_pdf(file.path(args[6], "Fig4c.pdf"), width = 5, height = 5 * 595/730)
  draw_paper_eggNOG(pie, pie_colours, paper_categories)
  invisible(grDevices::dev.off())
} else {
  ggsave(file.path(args[6], "Fig4c.pdf"), c_plot, width = 5.0, height = 3.6)
}
ggsave(file.path(args[6], "Fig4d.pdf"), d, width = 4.7, height = if (paper_layout) 4.9 else 4.0)
write.csv(food_marks, file.path(args[6], "Fig4a_significance.csv"), row.names = FALSE)
write.csv(ibd_marks, file.path(args[6], "Fig4d_significance.csv"), row.names = FALSE)
write.csv(pie, file.path(args[6], "Fig4c_aggregated_proportions.csv"), row.names = FALSE)
