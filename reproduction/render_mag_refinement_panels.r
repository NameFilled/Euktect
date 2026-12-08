# Render Fig. 3b–g from the complete MAG summary and four example tables.
args <- commandArgs(trailingOnly = TRUE)
paper_layout <- "--paper-layout" %in% args
if (paper_layout) args <- args[args != "--paper-layout"]
require_binding <- "--bound-inputs" %in% args
if (require_binding) args <- args[args != "--bound-inputs"]
if (length(args) != 4L || file.exists(args[4])) {
  stop("Usage: Rscript render_mag_refinement_panels.r [--bound-inputs] OVERVIEW_DIRECTORY PLOT_TABLES EXAMPLE_TRACES NEW_OUTPUT_DIRECTORY")
}
suppressPackageStartupMessages(library(ggplot2))
before <- read.csv(file.path(args[1], "Fig3b_before.csv"))
after <- read.csv(file.path(args[1], "Fig3b_after.csv"))
outcomes <- read.csv(file.path(args[2], "fig3b_outcomes.csv"))
quality <- read.csv(file.path(args[2], if (require_binding) "all.csv" else "successful_refinement_pairs.csv"))
trace_receipt_path <- file.path(args[3], "receipt.json")
trace_receipt <- if (file.exists(trace_receipt_path)) jsonlite::fromJSON(trace_receipt_path) else NULL
cohort_hash <- trace_receipt$cohort_summary_receipt_sha256
if (require_binding && (length(cohort_hash) != 1L || !grepl("^[0-9a-f]{64}$", cohort_hash))) {
  stop("Expected traces from a complete, receipt-bound refinement summary")
}
if (!is.null(cohort_hash)) {
  input_receipts <- setNames(file.path(args[1:3], "receipt.json"), c("overview", "plot_tables", "traces"))
  plot_receipt <- jsonlite::fromJSON(input_receipts[["plot_tables"]])
  if (!identical(cohort_hash, plot_receipt$cohort_summary_receipt_sha256)) {
    stop("Example traces and paired quality tables come from different refinement summaries")
  }
  file_hash <- function(path) digest::digest(file = path, algo = "sha256")
  overview_receipt <- jsonlite::fromJSON(input_receipts[["overview"]])
  if (!identical(overview_receipt$inputs_sha256$outcomes, plot_receipt$output_sha256[["fig3b_outcomes.csv"]])) {
    stop("Quality overview was prepared from a different outcome table")
  }
  for (filename in c("Fig3b_before.csv", "Fig3b_after.csv")) {
    if (!identical(file_hash(file.path(args[1], filename)), overview_receipt$outputs_sha256[[filename]])) {
      stop("Quality overview table differs from its receipt: ", filename)
    }
  }
  for (filename in c("fig3b_outcomes.csv", "all.csv")) {
    if (!identical(file_hash(file.path(args[2], filename)), plot_receipt$output_sha256[[filename]])) {
      stop("Refinement plot table differs from its receipt: ", filename)
    }
  }
}
if (sum(before$count) != 6411L || sum(outcomes$count) != 427L || anyDuplicated(quality$bin) ||
    sum(outcomes$count[outcomes$outcome != "no_passing_point_observed"]) != nrow(quality)) {
  stop("Overview, cohort outcomes and paired quality tables disagree")
}
before$quality <- factor(before$quality, levels = c("HQ", "MQ", "LQ"))
before$completeness <- factor(before$completeness, levels = c(">=90", "50-90", "<50"))
after$quality <- factor(after$quality, levels = c("HQ", "MQ"))
after$source <- factor(after$source, levels = c("refined", "original"))

stacked <- function(data, fill_name, colours, legend, title, proportional = FALSE) {
  data <- data[data$count > 0L, ]
  data$width <- if (proportional) data$count / ave(data$count, data$quality, FUN = sum) else data$count
  ggplot(data, aes(width, quality, fill = .data[[fill_name]])) +
    geom_col() + geom_text(aes(label = count), position = position_stack(vjust = 0.5), size = 2.8,
                           check_overlap = TRUE) +
    scale_fill_manual(values = colours, name = legend) +
    labs(title = title, x = if (proportional) "Share within grade" else "MAG count", y = NULL) +
    theme_bw(base_size = 9) +
    theme(legend.position = "bottom", panel.grid.major.y = element_blank(), legend.key.width = unit(0.4, "cm"))
}
before_plot <- stacked(before, "completeness", c("<50" = "#FDC6C4", "50-90" = "#FC6465", ">=90" = "#BE0000"),
                       "Completeness (%)", "Before refinement", proportional = TRUE) +
  scale_x_continuous(labels = scales::label_percent())
after_plot <- stacked(after, "source", c(original = "#BD388A", refined = "#BAB4D2"),
                      "MAG source", "MQ and HQ after refinement")
outcome_names <- c(LQ_to_MQ = "Refined to MQ", LQ_to_HQ = "Refined to HQ", MQ_to_HQ = "Refined to HQ",
                   no_passing_point_observed = "No solution")
outcomes$display <- unname(outcome_names[outcomes$outcome])
pies <- lapply(c("LQ", "MQ"), function(grade) {
  ggplot(subset(outcomes, input_quality == grade & count > 0L), aes("", count, fill = display)) +
    geom_col(colour = "white") + coord_polar(theta = "y") +
    geom_text(aes(label = count), position = position_stack(vjust = 0.5), size = 3) +
    scale_fill_manual(values = c("Refined to MQ" = "#94C47D", "Refined to HQ" = "#F0CF7F",
                                  "No solution" = "#E7872B"), name = NULL) +
    labs(title = paste(grade, "MAG refinement")) + theme_void(base_size = 9) +
    theme(legend.position = "bottom", plot.title = element_text(hjust = 0.5))
})

draw_paper_overview <- function(before, after, outcomes) {
  # The coordinates are in a fixed 800 x 852 artwork frame, traced from Fig. 3b.
  grid::grid.newpage()
  grid::pushViewport(grid::viewport(xscale = c(0, 800), yscale = c(0, 852)))
  on.exit(grid::popViewport())
  X <- function(x) grid::unit(x, "native")
  Y <- function(y) grid::unit(852 - y, "native")
  box <- function(l, t, r, b, fill = NA, stroke = NA, width = 0.55) {
    grid::grid.rect(X(l), Y(t), X(r-l), X(b-t), just = c("left", "top"),
                    gp = grid::gpar(fill = fill, col = stroke, lwd = width))
  }
  line <- function(x, y, colour = "#282828", width = 1.05, lty = 1) {
    grid::grid.lines(X(x), Y(y), gp = grid::gpar(col = colour, lwd = width, lty = lty, lineend = "butt"))
  }
  label <- function(x, y, value, size = 10, face = "bold", just = "centre", angle = 0) {
    grid::grid.text(value, X(x), Y(y), just = just, rot = angle,
                    gp = grid::gpar(fontfamily = "Helvetica", fontface = face, fontsize = size))
  }
  completion <- c("<50" = "#FDC6C4", "50-90" = "#FC6465", ">=90" = "#BE0000")
  source <- c(original = "#BD388A", refined = "#BAB4D2")
  status <- c("No solution" = "#E7872B", "Refined to HQ" = "#F0CF7F", "Refined to MQ" = "#94C47D")

  label(226, 25, "Before refined MAG overview", 10.8)
  label(224, 52, "MAG completeness", 9.6)
  for (i in seq_along(completion)) {
    x <- c(110, 172, 275)[i]
    box(x, 64, x + 17, 81, completion[i], "#C8C8C8")
    label(x + 20, 72, c("<0.5", "≥0.5 <0.9", "≥0.9")[i], 9.1, just = "left")
  }
  for (x in seq(73, 365, length.out = 5)) line(rep(x, 2), c(101, 391), "#A7A7A7", 0.6)
  for (i in seq_along(c("LQ", "MQ", "HQ"))) {
    grade <- c("LQ", "MQ", "HQ")[i]
    y <- c(155, 247, 339)[i]
    counts <- before$count[match(paste(grade, names(completion)), paste(before$quality, before$completeness))]
    edges <- 73 + 292 * c(0, cumsum(counts)) / sum(counts)
    label(18, y, grade, 9.0, just = "left")
    for (j in which(counts > 0)) {
      a <- edges[j]; b <- edges[j+1]; mid <- mean(c(a, b))
      box(a, y-32, b, y+32, completion[j], "#BDA8A0", 0.36)
      if (b-a >= 35) {
        label(mid, y, counts[j], 13.1)
      } else if (j == 3) {
        label(mid+14, y, counts[j], 12.2)
      } else {
        line(rep(mid, 2), c(y-49, y-17), width = 1.05)
        label(mid, y-48, counts[j], 12.2)
      }
    }
  }
  box(52, 88, 400, 397, stroke = "#202020", width = 1.6)
  line(c(347, 356, 356, 512), c(186, 198, 205, 205), width = 1.45, lty = "22")
  line(c(360, 479, 512), c(278, 695, 695), width = 1.45, lty = "22")

  label(225, 445, "After refined MQ&HQ MAG\noverview", 10.8)
  after_x <- function(value) 55 + 327 * value / max(550, sum(after$count[after$quality == "MQ"]))
  for (tick in seq(100, 500, 100)) {
    x <- after_x(tick)
    line(rep(x, 2), c(487, 754), "#B8B8B8", 0.61)
    label(x, 784, tick, 9.1, just = "right", angle = 90)
  }
  for (i in 1:2) {
    grade <- c("MQ", "HQ")[i]; y <- c(560, 681)[i]
    counts <- after$count[match(paste(grade, names(source)), paste(after$quality, after$source))]
    edges <- after_x(c(0, cumsum(counts)))
    label(18, y, grade, 9.0, just = "left")
    for (j in which(counts > 0)) {
      box(edges[j], y-43, edges[j+1], y+43, source[j], "#AD9ABF", 0.4)
      offset <- if (edges[j+1]-edges[j] < 28) 11 else 0
      label(mean(edges[j:(j+1)]) + offset, y, counts[j], 13.1)
    }
  }
  box(48, 469, 400, 770, stroke = "#202020", width = 1.6)
  label(257, 636, "MAG source", 10.7, just = "left")
  for (i in seq_along(source)) {
    y <- c(700, 666)[i]
    box(257, y-14, 286, y+14, source[i], "#C4BECA")
    label(294, y, names(source)[i], 10.3, just = "left")
  }
  label(225, 829, "MAG count", 9.5)

  pie <- function(y, grade) {
    subset <- outcomes[outcomes$input_quality == grade, ]
    order <- rev(names(status))
    counts <- subset$count[match(order, subset$display)]
    counts[is.na(counts)] <- 0
    edges <- c(0, cumsum(counts)) * 2*pi / sum(counts)
    for (j in which(counts > 0)) {
      angle <- seq(edges[j], edges[j+1], length.out = 160)
      grid::grid.polygon(X(c(650, 650 + 132*sin(angle))), Y(c(y, y - 132*cos(angle))),
                         gp = grid::gpar(fill = status[order[j]], col = "#DDD8C9", lwd = 0.7))
      mid <- mean(edges[j:(j+1)])
      xy <- function(r) c(650 + r*sin(mid), y - r*cos(mid))
      if (counts[j]/sum(counts) < 0.08) {
        line(c(xy(122)[1], xy(147)[1]), c(xy(122)[2], xy(147)[2]))
        point <- xy(162)
      } else {
        point <- xy(65)
      }
      label(point[1], point[2], counts[j], 13.0)
    }
    label(650, y-151, paste(grade, "MAG refinement"), 12.1)
  }
  pie(181, "LQ")
  label(555, 352, "refinement status", 11.8, just = "left")
  for (i in seq_along(status)) {
    y <- 384 + 35 * (i-1)
    box(553, y-16, 586, y+16, status[i], "#BDBDBD")
    label(598, y, names(status)[i], 11.2, face = "plain", just = "left")
  }
  pie(673, "MQ")
}

baseline <- quality$original_completeness - 5 * quality$original_contamination
refined <- quality$refined_completeness - 5 * quality$refined_contamination
paired <- list(statistic = NA_real_, p.value = NA_real_)
if (length(refined) && any(refined != baseline)) {
  paired <- wilcox.test(refined, baseline, paired = TRUE, exact = FALSE, correct = TRUE)
}
sign <- if (is.na(paired$p.value)) "No nonzero paired differences" else if (paired$p.value < 0.001) "***" else if (paired$p.value < 0.01) "**" else if (paired$p.value < 0.05) "*" else "NS"
quality_pairs <- data.frame(bin = rep(quality$bin, 2), score = c(baseline, refined),
  state = factor(rep(c("Original", "Refined"), each = nrow(quality)), levels = c("Original", "Refined")),
  grade = c(quality$original_quality, quality$refined_quality))
c_plot <- ggplot(quality_pairs, aes(state, score)) +
  geom_line(aes(group = bin), colour = "grey55", alpha = 0.32, linewidth = 0.28) +
  geom_boxplot(aes(fill = state), outlier.shape = NA, alpha = 0.5, width = 0.34) +
  geom_point(aes(colour = grade), position = position_jitter(seed = 17, width = 0.09, height = 0), size = 1.1) +
  scale_fill_manual(values = c("#B93887", "#B6AACD"), guide = "none") +
  scale_colour_manual(values = c(LQ = "grey55", MQ = "#94C47D", HQ = "#F0CF7F"),
                      breaks = if (paper_layout) c("LQ", "MQ", "HQ") else ggplot2::waiver(),
                      name = if (paper_layout) "MAG quality type" else "MAG quality") +
  labs(x = NULL, y = "Completeness - 5 × contamination", subtitle = paste("Paired Wilcoxon:", sign)) +
  theme_bw(base_size = 9)
if (!length(refined)) {
  c_plot <- ggplot() + annotate("text", x = 0, y = 0, label = "No successful refinements") + theme_void()
}
if (paper_layout && length(refined)) {
  top <- max(refined, baseline) + 0.10
  c_plot <- c_plot + labs(title = "Quality Comparison of Successfully Refined MAGs", subtitle = NULL,
                         y = "MAG Quality Score\n(completeness - 5×contamination)") +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "#D01D22", linewidth = 0.52) +
    annotate("segment", x = 1, xend = 2, y = top, yend = top, linewidth = 0.35) +
    annotate("segment", x = c(1, 2), xend = c(1, 2), y = top, yend = top - 0.04, linewidth = 0.35) +
    annotate("text", x = 1.5, y = top + 0.07, label = sign, size = 3.2, fontface = "bold") +
    theme(text = element_text(family = "sans"),
          plot.title = element_text(face = "bold", hjust = 0.5, size = 12),
          axis.title = element_text(face = "bold", size = 12),
          axis.text = element_text(colour = "black", size = 11),
          axis.text.x = element_text(face = "bold"),
          legend.position = "inside", legend.position.inside = c(0.80, 0.32),
          legend.title = element_text(face = "bold", size = 11.5), legend.text = element_text(size = 10.5))
}

traces <- lapply(letters[4:7], function(panel) {
  path <- file.path(args[3], paste0("Fig3", panel, "_trace.csv"))
  if (!is.null(cohort_hash) &&
      !identical(file_hash(path), trace_receipt[[panel]]$plot_sha256)) {
    stop("Example trace differs from its receipt: ", panel)
  }
  data <- read.csv(path)
  if (nrow(data) < 2L || anyDuplicated(data$threshold) || sum(data$threshold == 0) != 1L ||
      length(unique(data$mag_id)) != 1L || any(!data$highlight %in% c(0, 1)) || sum(data$highlight) > 1L) {
    stop("Invalid refinement example trace: ", panel)
  }
  marked <- data[data$highlight == 1, ]
  if (paper_layout && panel %in% c("d", "e") && nrow(marked)) {
    data <- data[data$threshold <= marked$threshold, ]
  }
  long <- data.frame(threshold = rep(data$threshold, 2), value = c(data$completeness, data$contamination),
                     metric = rep(c("Completeness", "Contamination"), each = nrow(data)))
  plot <- ggplot(long, aes(threshold, value, colour = metric)) +
    geom_hline(yintercept = c(0.05, 0.1, 0.5, 0.9), linetype = "dashed", colour = "grey75") +
    geom_line(linewidth = 0.55, na.rm = TRUE) + geom_point(size = 1.5, na.rm = TRUE) +
    scale_colour_manual(values = c(Completeness = "#C03830", Contamination = "#317EC2"), name = NULL) +
    scale_x_continuous(breaks = seq(0, 1, 0.25)) +
    labs(title = data$mag_id[1], subtitle = data$label[1], x = "Threshold", y = "Quality fraction") +
    theme_bw(base_size = 9) + theme(legend.position = "bottom")
  if (nrow(marked)) {
    plot <- plot + geom_vline(xintercept = marked$threshold, linetype = "dashed", colour = "#C03830") +
      labs(subtitle = sprintf("%s at %.12g", marked$label, marked$threshold))
  }
  if (paper_layout) {
    transition <- c(d = "LQ-MQ", e = "LQ-HQ", f = "MQ-HQ", g = "NO SOLUTION")[[panel]]
    threshold <- if (nrow(marked)) sprintf("%s threshold: %.8g",
                   c(d = "MQ", e = "HQ", f = "HQ", g = "Exit")[[panel]], marked$threshold) else NULL
    plot <- plot + labs(title = transition, subtitle = NULL,
                        x = paste("threshold", data$mag_id[1], sep = "\n"), y = "Value") +
      theme(legend.position = "none", plot.title = element_text(face = "bold", size = 13.5),
            axis.title = element_text(face = "bold", size = 10.8),
            axis.text = element_text(colour = "black", face = "bold", size = 10.4))
    plot <- ggplotGrob(plot)
    if (!is.null(threshold)) {
      title <- plot$layout[plot$layout$name == "title", ]
      note <- grid::textGrob(threshold, x = grid::unit(1, "npc"), just = "right",
                             gp = grid::gpar(fontface = "bold", fontsize = 10.6, col = "#A72C25"))
      plot <- gtable::gtable_add_grob(plot, note, t = title$t, l = title$l, r = title$r)
    }
  }
  plot
})

if (!dir.create(args[4])) stop("Could not create output directory")
b_device <- if (paper_layout) grDevices::cairo_pdf else grDevices::pdf
b_device(file.path(args[4], "Fig3b.pdf"), width = if (paper_layout) 6.5 else 9,
         height = if (paper_layout) 6.5 * 852/800 else 6, onefile = TRUE)
if (paper_layout) {
  draw_paper_overview(before, after, outcomes)
} else {
  grid::grid.newpage()
  layout <- grid::grid.layout(2, 2, widths = grid::unit(c(1.35, 1), "null"))
  grid::pushViewport(grid::viewport(layout = layout))
  for (i in 1:2) {
    print(list(before_plot, after_plot)[[i]], vp = grid::viewport(layout.pos.row = i, layout.pos.col = 1))
    print(pies[[i]], vp = grid::viewport(layout.pos.row = i, layout.pos.col = 2))
  }
  grid::popViewport()
}
invisible(grDevices::dev.off())
ggsave(file.path(args[4], "Fig3c.pdf"), c_plot, width = 5.3,
       device = if (paper_layout) grDevices::cairo_pdf else grDevices::pdf,
       height = if (paper_layout) 5.8 else 4.3)
for (i in seq_along(traces)) {
  device <- if (require_binding) grDevices::cairo_pdf else grDevices::pdf
  ggsave(file.path(args[4], paste0("Fig3", letters[i + 3], ".pdf")), traces[[i]],
         device = device, width = 4.5, height = 3.4)
}
write.csv(quality_pairs, file.path(args[4], "Fig3c_quality_pairs.csv"), row.names = FALSE)
write.csv(data.frame(n = length(refined), signed_rank = unname(paired$statistic), p = paired$p.value),
          file.path(args[4], "Fig3c_paired_test.csv"), row.names = FALSE)
if (!is.null(cohort_hash)) {
  filenames <- c(paste0("Fig3", letters[2:7], ".pdf"), "Fig3c_quality_pairs.csv", "Fig3c_paired_test.csv")
  paths <- setNames(file.path(args[4], filenames), filenames)
  jsonlite::write_json(list(cohort_summary_receipt_sha256 = cohort_hash,
                           inputs_sha256 = as.list(vapply(input_receipts, file_hash, character(1))),
                           outputs_sha256 = as.list(vapply(paths, file_hash, character(1)))),
                       file.path(args[4], "receipt.json"), auto_unbox = TRUE, pretty = TRUE)
}
