# Launched by check_r.py in the scratch directory. R 4.5 and lars 1.3.
suppressPackageStartupMessages(library(lars))
base <- './'
out <- './'
source(paste0(base,'lasso.R'))
# Import the single regression function, no top-level scripts or sample paths.
exprs <- parse(paste0(base,'SDF_TimeSeries_Regressions.R'))
stopifnot(identical(as.character(exprs[[1]][[2]]),'FF_regression'))
eval(exprs[[1]])
print(R.version.string)
print(packageVersion("lars"))
scales <- read.csv(paste0(base,'paths.csv'))$s
mu0 <- (0:18)*.05
ridge <- 10^seq(-5,-8,by=-.25)
# Compute the same truncated covariance and projected mean as the original
# sigma_tilde and mu_tilde products using the nonzero singular values.
mom <- function(x,s){
  z=sweep(x,2,s,'*')
  v=svd(scale(z,center=TRUE,scale=FALSE)/sqrt(nrow(z)-1),nu=0)
  ok=v$d^2>1e-10
  V=v$v[,ok,drop=FALSE]
  d=v$d[ok]
  a=colMeans(z)
  B=outer(a,rep(1,19))+outer(rep(mean(a),length(a)),mu0)
  list(G=tcrossprod(sweep(V,2,d,'*')),h=V%*%crossprod(V,B),V=V,d=d,B=B)
}
# The author function is unchanged. On the 1507-node problem supply a Gram
# matrix and truncate only after reaching both requested knots.
pathg <- function(gram,hh,s,k){
  p=length(s)
  steps=min(8*p,120)
  repeat{
    xx=matrix(0,min(steps+1,p),p)
    xx[1,]=hh
    fun=lasso
    environment(fun)=environment()
    lars=function(x,y,...){
      lars::lars(x,y,...,Gram=gram,max.steps=steps)
    }
    b=fun(xx,c(1,rep(0,nrow(xx)-1)),0,kmin=1,kmax=max(k))
    idx=match(k,b[[2]])
    if(!anyNA(idx))break
    if(steps>=8*p)stop('path did not reach requested K')
    steps=min(steps*2,8*p)
  }
  raw=sweep(b[[1]][idx,,drop=FALSE],2,s,'*')
  raw/abs(rowSums(raw))
}
# Second check on winners with the actual dense augmented design, no Gram
# shortcut. Only bound the number of steps for the large tree problem.
direct <- function(m,i,j,s,k){
  X=tcrossprod(sweep(m$V,2,m$d,'*'),m$V)
  y=drop(m$V%*%(crossprod(m$V,m$B[,i])/m$d))
  f=lasso
  if(length(s)>100){
    environment(f)=environment()
    lars=function(x,y,...)lars::lars(x,y,...,max.steps=150)
  }
  b=f(X,y,ridge[j],kmin=1,kmax=k)
  wt=b[[1]][match(k,b[[2]]),]*s
  wt/abs(sum(wt))
}
res=list();grids=list();coefrows=list()
for(lab in c('ts32','ts64','tree')){
  file=paste0(base,lab,'.bin')
  x=matrix(readBin(file,'double',n=file.size(file)/8),nrow=636)
  k=if(lab=='tree')c(10,40) else ncol(x)
  s=if(lab=='tree')scales else rep(1,ncol(x))
  a=mom(x[1:240,],s)
  b=mom(x[1:360,],s)
  cat('Start',lab,as.character(Sys.time()),'\n')
  flush.console()
  grid=list()
  for(j in seq_along(ridge)){
    g=a$G;diag(g)=diag(g)+ridge[j]
    for(i in seq_along(mu0)){
      w=pathg(g,a$h[,i],s,k)
      v=x[241:360,]%*%t(w)
      grid[[length(grid)+1]]=data.frame(k=k,i=i,j=j,valid=colMeans(v)/apply(v,2,sd))
    }
  }
  g=do.call(rbind,grid)
  grids[[lab]]=g
  for(n in k){
    sel=g[g$k==n,]
    opt=sel[which.max(sel$valid),]
    H=b$G;diag(H)=diag(H)+ridge[opt$j]
    w=drop(pathg(H,b$h[,opt$i],s,n))
    wd=direct(b,opt$i,opt$j,s,n)
    stopifnot(max(abs(w-wd))<1e-6)
    nz=which(wd!=0)
    model=paste0(if(lab=='tree')'AP' else 'TS',n)
    coefrows[[model]]=data.frame(model=model,idx0=nz-1,weight=wd[nz])
    ret=drop(x[361:636,]%*%wd)
    sdf=ret/mean(ret)
    # position vectors for the actual names in the supplied CSV (Date is column 1)
    keys=list(FF3=c(2,3,4),FF5=c(2,3,4,5,6),XSF=c(2,3,5,6),FF11=as.numeric(2:12))
    for(nm in names(keys)){
      rr=FF_regression(sdf,base,keys[[nm]])
      res[[length(res)+1]]=data.frame(model=model,factors=nm,lambda0=mu0[opt$i],lambda2=ridge[opt$j],
        valid=opt$valid,sr=mean(ret)/sd(ret),alpha=rr[1],se=rr[2],t=rr[3],direct_vs_gram=max(abs(w-wd)))
    }
    cat(model,opt$i,opt$j,opt$valid,mean(ret)/sd(ret),'\n')
    flush.console()
  }
}
results=do.call(rbind,res)
write.csv(results,paste0(out,'R_final.csv'),row.names=FALSE)
write.csv(do.call(rbind,grids),paste0(out,'R_grid.csv'),row.names=FALSE)
write.csv(do.call(rbind,coefrows),paste0(out,'R_weights.csv'),row.names=FALSE)
print(results)
