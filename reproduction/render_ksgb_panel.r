#!/usr/bin/env Rscript
# Render the Fig. 3i count layers from the ranked kSGB and MAG cohort tables.
args <- commandArgs(trailingOnly = TRUE)
paper_layout <- "--paper-layout" %in% args
if (paper_layout) args <- args[args != "--paper-layout"]
if (!length(args) %in% c(3L, 4L)) {
    stop("Usage: Rscript render_ksgb_panel.r top20.csv mag_cohort.csv output.pdf [top20_receipt.json]")
}
if (file.exists(args[3])) stop("Output already exists")
if (length(args) == 4L) {
    note <- jsonlite::fromJSON(args[4])
    hash <- function(path) digest::digest(file = path, algo = "sha256")
    if (is.null(note$bound_mash_classification_sha256) ||
        !identical(note$output_sha256[["top20.csv"]], hash(args[1])) ||
        !identical(note$mag_table_sha256, hash(args[2]))) {
        stop("Fig. 3i inputs must match the bound classification and top-taxon receipt")
    }
}

top <- read.csv(args[1], check.names = FALSE)
mags <- read.csv(args[2], check.names = FALSE)
required <- c("taxonomy", "species", "class", "MAG_count", "original_count", "refined_count")
stopifnot(identical(names(top)[seq_along(required)], required), nrow(top) > 0L,
          nrow(top) <= 20L, !anyDuplicated(top$taxonomy),
          all(c("MAG", "SGB_type", "category") %in% names(mags)), !anyDuplicated(mags$MAG))
categories <- names(top)[-seq_along(required)]
heatmap <- as.matrix(top[categories])
source_counts <- as.matrix(top[c("original_count", "refined_count")])
stopifnot(length(categories) > 0L, all(is.finite(heatmap)), all(heatmap >= 0),
          all(is.finite(source_counts)), all(source_counts >= 0),
          all(rowSums(heatmap) == top$MAG_count & rowSums(source_counts) == top$MAG_count))

known <- mags[mags$SGB_type == "kSGB", ]
sample_pattern <- "^(original|refined)_([A-Z]+[0-9]+)_"
if (!all(grepl(sample_pattern, known$MAG))) stop("Cannot recover sample accession from MAG identifier")
known$sample <- sub(paste0(sample_pattern, ".*$"), "\\2", known$MAG)
known$category <- trimws(known$category)
known$category[is.na(known$category) | known$category == ""] <- "uncategorized"
stopifnot(all(known$category %in% categories))
stopifnot(all(c("taxonomy", "source") %in% names(known)))
top_mags <- known[known$taxonomy %in% top$taxonomy, ]
heatmap_replay <- table(factor(top_mags$taxonomy, levels = top$taxonomy),
                       factor(top_mags$category, levels = categories))
source_replay <- table(factor(top_mags$taxonomy, levels = top$taxonomy),
                      factor(top_mags$source, levels = c("original", "refined")))
stopifnot(sum(heatmap_replay) == nrow(top_mags), sum(source_replay) == nrow(top_mags),
          all(heatmap_replay == heatmap), all(source_replay == source_counts))
samples <- vapply(categories, function(category) {
    length(unique(known$sample[known$category == category]))
}, integer(1))

class_colors <- c(Saccharomycetes = "#00BFFF", Pichiomycetes = "#FF4500",
                  Dipodascomycetes = "#32CD32", Sordariomycetes = "#FF0000",
                  Eurotiomycetes = "#DA70D6", Mucoromycetes = "#CD853F",
                  Dothideomycetes = "#FF1493", Microbotryomycetes = "#FFD700",
                  Tremellomycetes = "#9ACD32", Chlorophyceae = "#00FFFF")
class_fill <- unname(class_colors[top$class])
class_fill[is.na(class_fill)] <- "#8C8C8C"
heat_colors <- colorRampPalette(c("#FFF7BC", "#FEE391", "#FEC44F", "#FE9929",
                                  "#EC7014", "#CC4C02", "#993404", "#662506"))(256)
heat_index <- function(value) {
    1L + round(255L * (sqrt(value) - 1) / max(1, sqrt(max(heatmap)) - 1))
}
source_colors <- c("#C43E96", "#BAB4D8")
y <- rev(seq_len(nrow(top)))
x <- seq_along(categories)
category_labels <- gsub("_", " ", sub("^fermented_", "ferm. ", categories))
sample_upper <- max(samples, 1) * 1.19

draw_paper_ksgb <- function() {
    # Coordinates follow the original 1190 x 900 composition.
    paper_order <- c("dairy", "fermented_beverages", "alcohol", "fermented_meat",
                     "fermented_fruits_and_vegetables", "fermented_grains", "fermented_legumes",
                     "fermented_tubers_and_roots", "fermented_seeds", "probiotics")
    stopifnot(setequal(categories, paper_order))
    matrix <- heatmap[, paper_order, drop = FALSE]
    sample_counts <- samples[paper_order]
    food_labels <- c("dairy", "ferm.beverages", "alcohol", "ferm. meat", "ferm. fruits&vegetables",
                     "ferm. grains", "ferm. legumes", "ferm. tubers&roots", "ferm. seeds", "probiotics")
    grid::grid.newpage()
    grid::pushViewport(grid::viewport(xscale = c(0, 1190), yscale = c(0, 900)))
    on.exit(grid::popViewport())
    X <- function(x) grid::unit(x, "native")
    Y <- function(y) grid::unit(900 - y, "native")
    box <- function(l, t, r, b, fill = NA, stroke = NA, w = 0.45) {
        grid::grid.rect(X(l), Y(t), X(r-l), X(b-t), just = c("left","top"),
                        gp = grid::gpar(fill = fill, col = stroke, lwd = w))
    }
    line <- function(x, y, col = "#262626", width = 0.9) {
        grid::grid.lines(X(x), Y(y), gp = grid::gpar(col = col, lwd = width))
    }
    label <- function(x, y, text, size = 10, face = "bold", just = "centre", angle = 0) {
        grid::grid.text(text, X(x), Y(y), just = just, rot = angle,
                        gp = grid::gpar(fontfamily = "Helvetica", fontface = face, fontsize = size))
    }

    label(42, 82, sprintf("TOP %d kSGB", nrow(top)), 15, just = "left")
    for (j in 1:2) {
        y <- c(72,105)[j]
        box(404, y-10, 425, y+10, source_colors[j])
        label(443, y, c("Original", "Refined")[j], 10.8, just = "left")
    }
    top_y <- 130
    bottom_y <- 731
    row_height <- (bottom_y - top_y) / nrow(top)
    heat_left <- 627
    cell_width <- 42.5
    bar_x <- function(n) 607 - n / max(165, max(top$MAG_count)) * 254
    ticks <- seq(0, max(top$MAG_count), by = 50)
    for (tick in ticks) {
        x <- bar_x(tick)
        line(rep(x, 2), c(top_y, bottom_y), "#B2B2B2", 0.7)
        label(x, 746, tick, 10.7)
    }
    for (i in seq_len(nrow(top))) {
        ty <- top_y + (i-1) * row_height
        by <- ty + row_height
        centre <- mean(c(ty, by))
        label(42, centre, top$species[i], 10.9, "bold.italic", "left")
        box(299, ty, 326, by, class_fill[i])
        split <- bar_x(top$refined_count[i])
        box(bar_x(top$MAG_count[i]), ty+1, split, by-1, source_colors[1])
        box(split, ty+1, 607, by-1, source_colors[2])
        for (j in which(matrix[i, ] > 0)) {
            lx <- heat_left + (j-1) * cell_width
            count <- matrix[i, j]
            box(lx, ty, lx + cell_width, by, heat_colors[heat_index(count)], "#D1CBB8", 0.36)
            label(lx + cell_width/2, centre, count, 10.1, "plain")
        }
    }
    box(338, top_y, 617, bottom_y, stroke = "#202020", w = 1.15)
    label(477, 794, "MAG count", 10.8)
    label(313, 757, "Class", 10.7, just = "left", angle = -90)
    line(c(heat_left+3, heat_left+10*cell_width), rep(bottom_y+3, 2), width = 1.2)

    bar_height <- function(value) value * 0.40
    for (j in seq_along(paper_order)) {
        lx <- heat_left + (j-1) * cell_width
        y <- top_y - bar_height(sample_counts[j])
        box(lx, y, lx+cell_width, top_y, "#BCBCBC", "#AAAAAA", 0.42)
        number_y <- if (sample_counts[j] >= 100) mean(c(top_y, y)) else y - 12
        label(lx+cell_width/2, number_y, sample_counts[j], 10.5, "plain", angle = 90)
        label(lx+17, bottom_y+15, food_labels[j], 10.1, just = "left", angle = -45)
    }
    for (tick in c(100, 200)) {
        label(625, top_y - bar_height(tick), tick, 8.9, just = "right")
    }
    label(577, 65, "Sample count", 10.6, angle = 90)
    label(1100, 438, "MAG number from categories", 10.6, angle = -90)
    colors <- seq(545, 341, length.out = 257L)
    for (i in seq_along(heat_colors)) box(1117, colors[i+1], 1148, colors[i], heat_colors[i])
    color_ticks <- 25 * seq_len(floor(max(matrix) / 25))
    for (value in color_ticks) {
        y <- colors[heat_index(value)]
        line(c(1117,1123), rep(y,2), "#FAE6BD", 0.55)
        line(c(1142,1148), rep(y,2), "#FAE6BD", 0.55)
        label(1158, y, value, 9.1, "plain", just = "left")
    }
}

if (paper_layout) {
    grDevices::cairo_pdf(args[3], width = 10.5, height = 10.5 * 900/1190,
                         family = "Helvetica", onefile = FALSE)
    draw_paper_ksgb()
    invisible(dev.off())
    quit(save = "no")
}

pdf(args[3], width = 11, height = max(6.2, 3.6 + nrow(top) * 0.18),
    family = "Helvetica", useDingbats = FALSE)
layout(matrix(c(1, 2, 3, 4, 5, 6, 7, 8), nrow = 2, byrow = TRUE),
       widths = c(2.6, 1.9, 4.7, 1.25), heights = c(1.15, 4.8))
par(mar = c(0, 0.15, 0.5, 0.05))
plot.new()
text(0, 0.3, sprintf("Top %d kSGBs", nrow(top)), adj = 0, font = 2, cex = 1.1)
plot.new()
legend("center", c("Original", "Refined"), fill = source_colors, bty = "n", border = NA, cex = 0.85)

par(mar = c(0, 0.25, 0.5, 0.12), xaxs = "i", yaxs = "i")
plot.new()
plot.window(c(0.5, length(x) + 0.5), c(0, sample_upper))
rect(x - 0.49, 0, x + 0.49, samples, col = "#BBBBBB", border = NA)
text(x, pmax(samples + sample_upper * 0.10, sample_upper * 0.20), samples, srt = 90, cex = 0.7)
mtext("Sample count", side = 2, line = 0, adj = 0, cex = 0.71)
plot.new()

par(mar = c(4.25, 0.15, 0, 0.05))
plot.new()
plot.window(c(0, 1), c(0.5, nrow(top) + 0.5))
text(0.01, y, top$species, adj = 0, font = 3, cex = 0.82)
rect(0.93, y - 0.5, 1, y + 0.5, border = NA, col = class_fill)
mtext("Class", side = 1, adj = 1, line = 0.25, cex = 0.7)

par(mar = c(4.25, 0.08, 0, 0.05))
plot.new()
plot.window(c(max(top$MAG_count) * 1.04, 0), c(0.5, nrow(top) + 0.5))
rect(0, y - 0.46, top$refined_count, y + 0.46, col = source_colors[2], border = NA)
rect(top$refined_count, y - 0.46, top$MAG_count, y + 0.46, col = source_colors[1], border = NA)
axis(1, cex.axis = 0.75, tck = -0.025)
mtext("MAG count", side = 1, line = 1.85, cex = 0.74)

par(mar = c(4.25, 0.25, 0, 0.12))
plot.new()
plot.window(c(0.5, length(x) + 0.5), c(0.5, nrow(top) + 0.5))
cells <- which(heatmap > 0, arr.ind = TRUE)
cell_x <- cells[, "col"]
cell_y <- y[cells[, "row"]]
counts <- heatmap[cells]
rect(cell_x - 0.49, cell_y - 0.48, cell_x + 0.49, cell_y + 0.48,
     col = heat_colors[heat_index(counts)], border = NA)
text(cell_x, cell_y, counts, cex = 0.73,
     col = ifelse(heat_index(counts) >= 165, "white", "black"))
axis(1, at = x, labels = FALSE, tck = 0)
text(x - 0.25, 0.35, category_labels, srt = -43, adj = 0, xpd = NA, cex = 0.66)

par(mar = c(4.25, 0.45, 0, 0.22))
plot.new()
plot.window(c(0, 1), c(0, 1))
edges <- seq(0.30, 0.77, length.out = 257L)
rect(0.05, head(edges, -1L), 0.21, tail(edges, -1L), col = heat_colors, border = NA)
color_ticks <- pretty(c(1, max(heatmap)))
color_ticks <- color_ticks[color_ticks >= 1 & color_ticks <= max(heatmap)]
text(0.27, edges[heat_index(color_ticks)], color_ticks, pos = 4, cex = 0.66)
text(0.81, 0.54, "MAG count by food category", srt = 90, cex = 0.70)
invisible(dev.off())
writeLines(paste(names(samples), samples, sep = "\t"))
