# SV1 第9章: Stanford の心臓移植データ（survival の heart）。固定の群と時間依存共変量の当てはめを比べる。
suppressMessages(library(survival))
h <- heart
# 固定の群: 1人1行に戻し、移植を一度でも受けたら移植群にする
fx <- do.call(rbind, lapply(split(h, h$id), function(d) {
  d <- d[order(d$stop), ]
  data.frame(time = max(d$stop), status = d$event[nrow(d)], trt = as.integer(any(d$transplant == 1)))
}))
show <- function(label, m) {
  s <- summary(m)
  cat(sprintf("%s: beta=%.3f se=%.3f HR=%.3f 95%%CI=(%.3f, %.3f)\n", label, coef(m), s$coef[, 3],
              s$conf.int[, 1], s$conf.int[, 3], s$conf.int[, 4]))
}
cat(sprintf("n=%d deaths=%d transplanted=%d\n", nrow(fx), sum(fx$status), sum(fx$trt)))
show("fixed group", coxph(Surv(time, status) ~ trt, data = fx, ties = "breslow"))
show("time-dependent", coxph(Surv(start, stop, event) ~ transplant, data = h, ties = "breslow"))
cat(R.version.string, "survival", as.character(packageVersion("survival")), "\n")
