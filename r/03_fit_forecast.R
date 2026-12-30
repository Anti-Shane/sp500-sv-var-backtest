# Run from this directory: Rscript 03_fit_forecast.R
for (pkg in c('stochvol', 'coda')) if (!requireNamespace(pkg, quietly=TRUE)) stop(paste('Install', pkg))
dir.create('results/r/r', recursive=TRUE, showWarnings=FALSE)
d <- read.csv('data/sp500_daily_returns.csv'); d$date <- as.Date(d$date)
train <- d[d$split == 'train', ]; test <- d[d$split == 'test', ]
stopifnot(nrow(train)>100, nrow(test)>0, max(train$date)<min(test$date),
 !anyDuplicated(d$date), !is.unsorted(d$date), all(is.finite(d$log_return_pct)))
# Training mean is fixed as a plug-in; innovations are Gaussian, no leverage.
train_mean <- mean(train$log_return_pct)
centered <- train$log_return_pct - train_mean
stopifnot(!any(centered == 0))
set.seed(260103); t0 <- Sys.time()
fit <- stochvol::svsample(centered, draws=8000, burnin=3000,
 priormu=c(0,100), priorphi=c(5,1.5), priorsigma=1, priornu=0, priorrho=NA,
 priorlatent0='stationary', n_chains=4, parallel='no', keeptime='last', quiet=TRUE, print_progress='automatic')
saveRDS(fit, 'results/r/sv_fit.rds')
params <- stochvol::para(fit, chain='all')[, c('mu','phi','sigma')]
param_matrix <- do.call(rbind, lapply(seq_along(params), function(i)
 data.frame(chain=i, iteration=seq_len(nrow(params[[i]])), as.matrix(params[[i]]))))
write.csv(param_matrix,'results/r/parameter_draws.csv',row.names=FALSE)
sm <- do.call(rbind,lapply(c('mu','phi','sigma'),function(nm) {
 x <- param_matrix[[nm]]; q <- quantile(x,c(.025,.5,.975))
 data.frame(parameter=nm, mean=mean(x), median=q[2], lower_95=q[1], upper_95=q[3])
}))
write.csv(sm,'results/r/parameter_summary.csv',row.names=FALSE)
gr <- coda::gelman.diag(params, autoburnin=FALSE, multivariate=FALSE)$psrf
es <- coda::effectiveSize(params)
diag <- data.frame(parameter=rownames(gr), rhat=gr[,1], rhat_upper=gr[,2], ess=es[rownames(gr)])
write.csv(diag,'results/r/diagnostics.csv',row.names=FALSE)
png('results/r/parameter_traces.png',width=1600,height=1100,res=130)
par(mfrow=c(3,1),mar=c(3,4,2,1))
for (nm in c('mu','phi','sigma')) {
 mat <- sapply(params,function(ch) as.numeric(ch[,nm]))
 matplot(mat,type='l',lty=1,col=c('#25567a','#c75439','#759348','#8c6aa7'),xlab='Retained draw',ylab=nm, main=paste('Trace:',nm))
}
dev.off()
# One fixed origin, the last training day: no test returns used in model or forecast.
set.seed(260104); pred <- predict(fit, steps=nrow(test))
# Long-horizon draws are not retained to keep the delivery small; monthly draws are retained.
v <- do.call(rbind, lapply(stochvol::predvola(pred, chain="all"), as.matrix))
y <- do.call(rbind, lapply(stochvol::predy(pred, chain="all"), as.matrix)) + train_mean
stopifnot(ncol(v)==nrow(test), nrow(v)==32000, all(is.finite(v)), all(v>0), all(is.finite(y)))
vol_mean <- colMeans(v); vol_low <- apply(v,2,quantile,.025); vol_high <- apply(v,2,quantile,.975)
predvar <- colMeans(v^2)
# Fixed-origin baseline: RMS of last 20 training returns, centered on training mean.
base_var <- mean(tail(centered,20)^2)
log_score <- vapply(seq_len(nrow(test)), function(j) {
 z <- dnorm(test$log_return_pct[j],mean=train_mean,sd=v[,j],log=TRUE); m <- max(z); m+log(mean(exp(z-m)))
},numeric(1))
base_log <- dnorm(test$log_return_pct,train_mean,sqrt(base_var),log=TRUE)
forecast <- data.frame(origin=max(train$date), date=test$date, horizon=seq_len(nrow(test)),
 actual_return_pct=test$log_return_pct, volatility_mean_pct=vol_mean,
 volatility_q025_pct=vol_low, volatility_q975_pct=vol_high,
 predictive_variance_pct2=predvar, baseline_variance_pct2=base_var,
 log_score_sv=log_score, log_score_baseline=base_log)
write.csv(forecast,'results/r/forecast_summary.csv',row.names=FALSE)
metrics <- data.frame(model=c('SV','Fixed 20-day historical RMS'), mean_log_score=c(mean(log_score),mean(base_log)),
 mse_squared_return=c(mean(((test$log_return_pct-train_mean)^2-predvar)^2),mean(((test$log_return_pct-train_mean)^2-base_var)^2)))
write.csv(metrics,'results/r/forecast_metrics.csv',row.names=FALSE)
png('results/r/forecast.png',width=1600,height=850,res=130)
plot(test$date,vol_mean,type='n',ylim=range(c(vol_low,vol_high,abs(test$log_return_pct))),
 xlab='2024 date',ylab='Daily percent',main='Fixed-origin SV forecast: latent volatility and observed returns')
polygon(c(test$date,rev(test$date)),c(vol_low,rev(vol_high)),col=adjustcolor('#8db8d0',.45),border=NA)
lines(test$date,vol_mean,col='#195781',lwd=2)
points(test$date,abs(test$log_return_pct),pch=16,cex=.35,col=adjustcolor('#9b4b31',.45))
legend('topright',c('Mean forecast volatility','95% interval for latent volatility','Absolute daily return'),col=c('#195781','#8db8d0','#9b4b31'),lty=c(1,1,NA),pch=c(NA,NA,16),bty='n',cex=.85)
dev.off()
writeLines(c(paste('Run UTC:',format(Sys.time(),tz='UTC',usetz=TRUE)),
 paste('Elapsed:',round(as.numeric(difftime(Sys.time(),t0,units='secs')),1),'seconds'),
 paste('Training mean, percent:', train_mean),
 'Seed fit: 260103; seed prediction: 260104; 4 chains; 3000 burn-in and 8000 retained draws per chain.',
 capture.output(sessionInfo())), 'results/r/run_info.txt')
print(sm); print(diag); print(metrics); cat('Elapsed:',round(as.numeric(difftime(Sys.time(),t0,units='secs')),1),'seconds\n')
