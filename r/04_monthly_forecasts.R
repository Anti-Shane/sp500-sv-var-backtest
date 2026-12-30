# Expanding-window, monthly refresh, marginal daily forecasts. Run from this folder.
for (pkg in c('stochvol','coda')) if (!requireNamespace(pkg,quietly=TRUE)) stop(paste('Install',pkg))
dir.create('results/r/monthly', showWarnings=FALSE, recursive=TRUE)
d <- read.csv('data/sp500_daily_returns.csv'); d$date <- as.Date(d$date)
stopifnot(!anyDuplicated(d$date), !is.unsorted(d$date), all(is.finite(d$log_return_pct)))
test <- d[d$split=='test',]; months <- unique(format(test$date,'%Y-%m'))
all_forecasts <- list(); all_diag <- list(); overall_start <- Sys.time()
for (k in seq_along(months)) {
 month <- months[k]; target <- test[format(test$date,'%Y-%m')==month, ]
 history <- d[d$date < min(target$date), ]; origin <- max(history$date)
 stopifnot(origin < min(target$date), nrow(target)>0, nrow(history)>=20)
 m <- mean(history$log_return_pct); z <- history$log_return_pct-m
 stopifnot(!any(z==0))
 set.seed(261000+k)
 fit <- stochvol::svsample(z, draws=8000, burnin=3000, thin=4, priormu=c(0,100),
  priorphi=c(5,1.5), priorsigma=1, priornu=0, priorrho=NA, priorlatent0='stationary',
  n_chains=4, parallel='no', keeptime='last',quiet=TRUE, print_progress='automatic')
 params <- stochvol::para(fit, chain='all')[,c('mu','phi','sigma')]
 gr <- coda::gelman.diag(params, autoburnin=FALSE,multivariate=FALSE)$psrf
 es <- coda::effectiveSize(params)
 all_diag[[k]] <- data.frame(month=month,origin=origin,parameter=rownames(gr),rhat=gr[,1],rhat_upper=gr[,2],ess=es[rownames(gr)])
 set.seed(262000+k); pred <- predict(fit,steps=nrow(target))
 # Pair each forecast with all four chains, and retain whole predictive object.
 v <- do.call(rbind,lapply(stochvol::predvola(pred,chain='all'),as.matrix))
 stopifnot(nrow(v)==8000,ncol(v)==nrow(target),all(is.finite(v)),all(v>0))
 base_var <- mean(tail(z,20)^2); actual <- target$log_return_pct
 logs <- vapply(seq_along(actual),function(j) {
  q <- dnorm(actual[j],mean=m,sd=v[,j],log=TRUE); qmax <- max(q); qmax+log(mean(exp(q-qmax)))
 },numeric(1))
 all_forecasts[[k]] <- data.frame(origin=origin,date=target$date,horizon=seq_len(nrow(target)),
  actual_return_pct=actual, train_mean_pct=m, volatility_mean_pct=colMeans(v),
  volatility_q025_pct=apply(v,2,quantile,.025),volatility_q975_pct=apply(v,2,quantile,.975),
  predictive_variance_pct2=colMeans(v^2),baseline_variance_pct2=base_var,
  log_score_sv=logs,log_score_baseline=dnorm(actual,m,sqrt(base_var),log=TRUE))
 saveRDS(list(fit=fit,prediction=pred,origin=origin,dates=target$date,mean_pct=m,
  fit_seed=261000+k,prediction_seed=262000+k),file.path('results/r/monthly',paste0(month,'.rds')))
 cat(month, 'origin',as.character(origin),'days',nrow(target),'\n'); flush.console()
}
f <- do.call(rbind,all_forecasts); di <- do.call(rbind,all_diag)
stopifnot(nrow(f)==nrow(test),all(f$date==test$date),all(f$origin < f$date))
write.csv(f,'results/r/monthly_forecast_summary.csv',row.names=FALSE)
write.csv(di,'results/r/monthly_diagnostics.csv',row.names=FALSE)
metrics <- data.frame(model=c('SV monthly refresh','20-day historical RMS monthly refresh'),
 mean_log_score=c(mean(f$log_score_sv),mean(f$log_score_baseline)),
 mse_squared_return=c(mean(((f$actual_return_pct-f$train_mean_pct)^2-f$predictive_variance_pct2)^2),
 mean(((f$actual_return_pct-f$train_mean_pct)^2-f$baseline_variance_pct2)^2)))
write.csv(metrics,'results/r/monthly_forecast_metrics.csv',row.names=FALSE)
png('results/r/monthly_forecast.png',width=1600,height=850,res=130)
plot(f$date,f$volatility_mean_pct,type='n',ylim=range(c(f$volatility_q025_pct,f$volatility_q975_pct,abs(f$actual_return_pct-f$train_mean_pct))),
 xlab='2024 date',ylab='Daily percent',main='Monthly-refresh SV forecasts and observed returns')
polygon(c(f$date,rev(f$date)),c(f$volatility_q025_pct,rev(f$volatility_q975_pct)),col=adjustcolor('#8db8d0',.4),border=NA)
lines(f$date,f$volatility_mean_pct,col='#195781',lwd=2)
points(f$date,abs(f$actual_return_pct-f$train_mean_pct),pch=16,cex=.35,col=adjustcolor('#9b4b31',.45))
legend('topright',c('Mean volatility','95% volatility interval','Absolute centered return'),col=c('#195781','#8db8d0','#9b4b31'),lty=c(1,1,NA),pch=c(NA,NA,16),bty='n',cex=.75)
dev.off()
cat('Elapsed',round(as.numeric(difftime(Sys.time(),overall_start,units='secs')),1),'seconds\n')
print(metrics); print(aggregate(cbind(rhat,ess)~parameter,di,function(x)c(min=min(x),max=max(x))))
