// Gaussian SV, non-centered stationary AR(1). Priors match the prior R stochvol run.
data {
  int<lower=1> T;
  vector[T] y;
}
parameters {
  real mu;
  real<lower=-1, upper=1> phi;
  real<lower=0> sigma;
  vector[T] z;
}
transformed parameters {
  vector[T] h;
  h[1] = mu + sigma / sqrt(1 - square(phi)) * z[1];
  for (t in 2:T) h[t] = mu + phi * (h[t-1] - mu) + sigma * z[t];
}
model {
  mu ~ normal(0, 100);
  target += beta_lpdf((phi + 1) / 2 | 5, 1.5);
  sigma ~ normal(0, 1);
  z ~ std_normal();
  y ~ normal(0, exp(h / 2));
}
