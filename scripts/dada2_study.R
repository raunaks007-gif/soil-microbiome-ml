#!/usr/bin/env Rscript
# Per-study DADA2 denoising and SILVA 138.1 genus assignment (Tier 1).

suppressPackageStartupMessages({
  library(dada2)
  library(ShortRead)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  stop("Usage: Rscript dada2_study.R <study_id> <fastq_dir> <out_dir> <silva_fa_gz>")
}
study_id <- args[1]
fastq_dir <- args[2]
out_dir <- args[3]
silva_path <- args[4]

set.seed(42)
nthreads <- 4L
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
filt_dir <- file.path(out_dir, "filtered")
dir.create(filt_dir, recursive = TRUE, showWarnings = FALSE)

fnFs <- sort(list.files(fastq_dir, pattern = "_1\\.fastq\\.gz$", full.names = TRUE))
fnRs <- sort(list.files(fastq_dir, pattern = "_2\\.fastq\\.gz$", full.names = TRUE))

if (length(fnFs) == 0 || length(fnFs) != length(fnRs)) {
  stop(sprintf("Mismatched or missing paired FASTQs in %s (F=%d, R=%d)", fastq_dir, length(fnFs), length(fnRs)))
}

sample.names <- sub("_1\\.fastq\\.gz$", "", basename(fnFs))
filtFs <- file.path(filt_dir, paste0(sample.names, "_F_filt.fastq.gz"))
filtRs <- file.path(filt_dir, paste0(sample.names, "_R_filt.fastq.gz"))
names(filtFs) <- sample.names
names(filtRs) <- sample.names

# Inspect median read lengths from the first sample to set adaptive truncLen
srF <- FastqStreamer(fnFs[1], n = 2000)
fqF <- yield(srF); close(srF)
srR <- FastqStreamer(fnRs[1], n = 2000)
fqR <- yield(srR); close(srR)

medF <- as.integer(median(width(fqF)))
medR <- as.integer(median(width(fqR)))
truncF <- max(100L, min(medF - 5L, 260L))
truncR <- max(100L, min(medR - 15L, 230L))
message(sprintf("[%s] %s | Median lengths F=%d, R=%d -> truncLen=c(%d, %d)",
                study_id, Sys.time(), medF, medR, truncF, truncR))

out <- filterAndTrim(
  fnFs, filtFs, fnRs, filtRs,
  truncLen = c(truncF, truncR),
  maxN = 0, maxEE = c(2, 3), truncQ = 2, rm.phix = TRUE,
  compress = TRUE, multithread = nthreads
)
message(sprintf("[%s] %s | filterAndTrim complete (%d samples)", study_id, Sys.time(), nrow(out)))

keep <- out[, "reads.out"] > 0 & file.exists(filtFs) & file.exists(filtRs)
filtFs <- filtFs[keep]
filtRs <- filtRs[keep]
sample.names.kept <- names(filtFs)

errF <- learnErrors(filtFs, nbases = 2e7, multithread = nthreads, randomize = TRUE)
message(sprintf("[%s] %s | learnErrors F complete", study_id, Sys.time()))
errR <- learnErrors(filtRs, nbases = 2e7, multithread = nthreads, randomize = TRUE)
message(sprintf("[%s] %s | learnErrors R complete", study_id, Sys.time()))

dadaFs <- dada(filtFs, err = errF, multithread = nthreads)
message(sprintf("[%s] %s | dada F complete", study_id, Sys.time()))
dadaRs <- dada(filtRs, err = errR, multithread = nthreads)
message(sprintf("[%s] %s | dada R complete", study_id, Sys.time()))

mergers <- mergePairs(dadaFs, filtFs, dadaRs, filtRs, minOverlap = 10, maxMismatch = 1, verbose = FALSE)
seqtab <- makeSequenceTable(mergers)

if (sum(seqtab) < 0.20 * sum(out[keep, "reads.out"])) {
  message(sprintf("[%s] Low merge rate; retrying mergePairs with justConcatenate=TRUE", study_id))
  mergers <- mergePairs(dadaFs, filtFs, dadaRs, filtRs, justConcatenate = TRUE, verbose = FALSE)
  seqtab <- makeSequenceTable(mergers)
}

# Filter out ultra-rare noise ASVs (< 5 reads across entire study) for computational tractability
n_asv_raw <- ncol(seqtab)
keep_asv <- colSums(seqtab) >= 5
if (sum(keep_asv) >= 50) {
  seqtab <- seqtab[, keep_asv, drop = FALSE]
}
message(sprintf("[%s] %s | ASV filter (>=5 reads): %d -> %d ASVs", study_id, Sys.time(), n_asv_raw, ncol(seqtab)))

seqtab.nochim <- removeBimeraDenovo(seqtab, method = "consensus", multithread = nthreads, verbose = FALSE)
message(sprintf("[%s] %s | chimeras removed (%d ASVs)", study_id, Sys.time(), ncol(seqtab.nochim)))

getN <- function(x) sum(getUniques(x))
qc <- data.frame(
  study_id = study_id,
  run_accession = sub("_1\\.fastq\\.gz$", "", rownames(out)),
  input = out[, "reads.in"],
  filtered = out[, "reads.out"],
  denoisedF = 0,
  denoisedR = 0,
  merged = 0,
  nonchim = 0,
  stringsAsFactors = FALSE
)
rownames(qc) <- qc$run_accession
qc[sample.names.kept, "denoisedF"] <- sapply(dadaFs, getN)
qc[sample.names.kept, "denoisedR"] <- sapply(dadaRs, getN)
qc[sample.names.kept, "merged"] <- sapply(mergers, getN)
qc[sample.names.kept, "nonchim"] <- rowSums(seqtab.nochim)
write.csv(qc, file.path(out_dir, sprintf("qc_%s.csv", study_id)), row.names = FALSE)

taxa <- assignTaxonomy(seqtab.nochim, silva_path, multithread = nthreads, tryRC = TRUE)
message(sprintf("[%s] %s | SILVA taxonomy assigned", study_id, Sys.time()))

genus <- as.character(taxa[, "Genus"])
genus[is.na(genus) | genus == "" | grepl("^uncultured|^metagenome|^Incertae", genus, ignore.case = TRUE)] <- "Unclassified"

asv_df <- as.data.frame(t(seqtab.nochim))
asv_df$Genus <- genus
genus_agg <- aggregate(. ~ Genus, data = asv_df, FUN = sum)
rownames(genus_agg) <- genus_agg$Genus
genus_agg$Genus <- NULL
genus_mat <- t(genus_agg)
write.csv(genus_mat, file.path(out_dir, sprintf("genus_counts_%s.csv", study_id)), row.names = TRUE)

# Clean intermediate filtered FASTQs to preserve disk space
unlink(filt_dir, recursive = TRUE)
message(sprintf("[%s] Done: %d samples, %d genera", study_id, nrow(genus_mat), ncol(genus_mat)))
