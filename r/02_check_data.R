# Run from this folder after 01_prepare_data.R; reads the saved snapshot.
d <- read.csv('data/sp500_daily_returns.csv', stringsAsFactors = FALSE)
d$date <- as.Date(d$date)
stopifnot(!anyNA(d), !anyDuplicated(d$date), !is.unsorted(d$date),
          all(is.finite(d$close)), all(d$close > 0),
          all(is.finite(d$log_return_pct)), all(d$split %in% c('train', 'test')))
# Every return after the first can be recomputed using the preceding saved close.
stopifnot(max(abs(d$log_return_pct[-1] - 100 * diff(log(d$close)))) < 1e-9)
summary_one <- function(x, label) {
 r <- x$log_return_pct
 data.frame(sample = label, start = min(x$date), end = max(x$date), n = length(r),
            mean_pct = mean(r), sd_pct = sd(r), median_pct = median(r),
            min_pct = min(r), max_pct = max(r))
}
out <- rbind(summary_one(d[d$split == 'train', ], 'train'),
             summary_one(d[d$split == 'test', ], 'test'))
write.csv(out, 'data/summary_statistics.csv', row.names = FALSE)
cat('Basic checks passed; within-snapshot return formula verified.\n')
print(out, row.names = FALSE, digits = 5)
