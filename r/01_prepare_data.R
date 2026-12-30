# Run from the repository root: Rscript r/01_prepare_data.R
# Install if needed: install.packages('quantmod', repos='https://cloud.r-project.org')
if (!requireNamespace('quantmod', quietly = TRUE)) stop('Please install quantmod first.')
dir.create('data', showWarnings = FALSE)
if (file.exists('data/sp500_daily_returns.csv'))
  stop('An input snapshot already exists. Move it before requesting a fresh download.')
# Download a buffer before the study period so its first return is defined.
raw <- quantmod::getSymbols('^GSPC', src = 'yahoo', from = '2015-12-01',
                            to = '2025-01-01', auto.assign = FALSE)
price <- quantmod::Cl(raw)
dates <- as.Date(zoo::index(price))
p <- as.numeric(price)
if (any(!is.finite(p)) || any(p <= 0) || anyDuplicated(dates) || is.unsorted(dates))
  stop('Price data failed checks: missing/nonpositive, duplicate, or unordered dates.')
ret <- c(NA_real_, 100 * diff(log(p)))
d <- data.frame(date = dates, close = p, log_return_pct = ret)
d <- subset(d, date >= as.Date('2016-01-01') & date <= as.Date('2024-12-31'))
if (any(!is.finite(d$log_return_pct))) stop('Missing returns in analysis period.')
d$split <- ifelse(d$date <= as.Date('2023-12-31'), 'train', 'test')
write.csv(d, 'data/sp500_daily_returns.csv', row.names = FALSE)
png('data/returns_plot.png', width = 1400, height = 650, res = 120)
plot(d$date, d$log_return_pct, type = 'l', col = '#274d70', xlab = 'Date',
     ylab = 'Daily log return (%)', main = 'S&P 500 daily returns: training and holdout')
abline(v = as.Date('2024-01-01'), col = '#d05040', lty = 2, lwd = 2)
legend('topright', legend = '2024 holdout begins', col = '#d05040', lty = 2, bty = 'n')
dev.off()
cat('Source: Yahoo Finance via quantmod; symbol ^GSPC; close (index).\n')
cat('Retrieved:', format(Sys.time(), tz = 'UTC', usetz = TRUE), '\n')
cat('Return: 100 * log(close_t / close_t-1), percent per trading day.\n')
for (s in c('train', 'test')) {
 x <- d[d$split == s, ]
 cat(sprintf('%s: %s to %s, %d returns; mean %.4f%%, SD %.4f%%\n',
             s, min(x$date), max(x$date), nrow(x), mean(x$log_return_pct), sd(x$log_return_pct)))
}
cat('R:', R.version.string, '\nquantmod:', as.character(packageVersion('quantmod')), '\n')
