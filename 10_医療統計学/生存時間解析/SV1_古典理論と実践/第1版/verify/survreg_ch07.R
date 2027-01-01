# SV1 第7章：R の survreg の出力（AFT 形）。例題7.2の8人のデータで、形状も推定する。
# 出力は survreg_ch07_result.txt に保存し、check_ch07.py が照合する。
#   Rscript survreg_ch07.R > survreg_ch07_result.txt
library(survival)

t <- c(2, 3, 5, 6, 4, 6, 8, 10)
d <- c(1, 1, 0, 1, 1, 0, 1, 0)
z <- c(0, 0, 0, 0, 1, 1, 1, 1)
fit <- survreg(Surv(t, d) ~ z, dist = "weibull",
               control = survreg.control(rel.tolerance = 1e-12, maxiter = 100))

cat("R", paste(R.version$major, R.version$minor, sep = "."), "\n")
cat("survival", as.character(packageVersion("survival")), "\n")
cat(sprintf("intercept %.6f\n", coef(fit)[1]))
cat(sprintf("z %.6f\n", coef(fit)[2]))
cat(sprintf("scale %.6f\n", fit$scale))
