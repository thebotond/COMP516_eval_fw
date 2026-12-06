args <- commandArgs(trailingOnly=TRUE)
library(synthpop)
library(jsonlite)
cfg <- fromJSON(args[2])
d <- read.csv(args[1], check.names=FALSE)
for (c in cfg$categorical) d[[c]] <- factor(d[[c]])
v <- names(d)
if (cfg$order == "target_first") v <- c(cfg$target,setdiff(v,cfg$target))
if (cfg$order == "target_last") v <- c(setdiff(v,cfg$target),cfg$target)
methods <- rep("cart",ncol(d)); names(methods) <- names(d)
methods[v[1]] <- "sample"
s <- syn(d,method=methods,visit.sequence=match(v,names(d)),k=cfg$n,m=1,
         proper=cfg$proper,cart.minbucket=cfg$minbucket,seed=cfg$seed,print.flag=FALSE)
write.csv(s$syn[,names(d),drop=FALSE],args[3],row.names=FALSE)

