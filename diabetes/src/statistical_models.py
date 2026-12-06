#!/usr/bin/env python3
"""Statistical tabular generators for the eval_fw CVD benchmark.

All classes implement:
    fit(frame: pandas.DataFrame) -> self
    sample(n_rows: int, seed: int) -> pandas.DataFrame

Train-only fitted schema; no test-set access; no hidden clipping, imputations
or repairs. Missing values are *not* supported by the initial preprocessed
CVD benchmark. Support for other datasets requires an appropriate schema,
missingness policies and further validation.

Models:
- IndependentMarginals: independent empirical distributions; negative control.
- EmpiricalRowBootstrap: resample whole records; privacy-unsafe diagnostic.
- ChowLiuTabular: discretised Chow-Liu maximum-weight spanning tree with
  Dirichlet-smoothed conditional tables; numeric bin inverse-quantile samples.
- MixedGaussianCategoricalMixture: likelihood-based joint mixture of Gaussian
  numerical measurements and component-conditional categorical multinomials.
"""
from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.metrics import mutual_info_score
from sklearn.preprocessing import StandardScaler, QuantileTransformer

LOGGER=logging.getLogger(__name__)


class IndependentMarginals:
    """Preserves only empirical univariate distributions in expectation.

    A deliberate structural failure control: all inter-column associations
    are destroyed in the population distribution. Individual draws may differ
    from observed marginals due to Monte Carlo variability.
    """
    def __init__(self, columns: list[str]) -> None:
        self.columns=list(columns)
        self.values_:dict[str,np.ndarray]={}

    def fit(self,df:pd.DataFrame):
        if df[list(self.columns)].isna().any().any():
            raise ValueError("Missing values not supported in this baseline.")
        self.values_={c:df[c].to_numpy(copy=True) for c in self.columns}
        return self

    def sample(self,n_rows:int,seed:int)->pd.DataFrame:
        if not self.values_:
            raise RuntimeError("Fit the model before sampling.")
        if n_rows<1: raise ValueError("n_rows must be positive.")
        rng=np.random.default_rng(seed)
        sampled={
            col:self.values_[col][rng.integers(0,len(self.values_[col]),size=n_rows)]
            for col in self.columns
        }
        return pd.DataFrame(sampled,columns=self.columns)


class EmpiricalRowBootstrap:
    """Whole-row sampling WITH replacement: does not invent new records.

    NEVER publish as anonymised synthetic data: every sampled record is an
    exact copy of a real development record, potentially identifying people.
    This is an audit-only memorisation stress-test / reference control.
    """
    def __init__(self, columns:list[str])->None:
        self.columns=list(columns)
        self.rows_:pd.DataFrame|None=None

    def fit(self,df:pd.DataFrame):
        self.rows_=df[self.columns].copy(deep=True).reset_index(drop=True)
        return self

    def sample(self,n_rows:int,seed:int)->pd.DataFrame:
        if self.rows_ is None:
            raise RuntimeError("Fit the model before sampling.")
        if n_rows<1:raise ValueError("n_rows must be positive.")
        rng=np.random.default_rng(seed)
        indices=rng.integers(0,len(self.rows_),size=n_rows)
        return self.rows_.iloc[indices].reset_index(drop=True)


@dataclass
class _QuantileBin:
    """Train-fitted numerical discretisation and within-bin quantile sampler."""
    n_bins:int
    cutpoints:np.ndarray
    numeric_values_by_bin:list[np.ndarray]
    integer_valued:bool

    @classmethod
    def fit(cls,values:np.ndarray,bins:int):
        x=np.asarray(values,dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Numerical bin training requires finite data.")
        if bins<2:raise ValueError("bins must be >= 2.")
        edges=np.unique(np.quantile(x,np.linspace(0,1,bins+1)))
        if len(edges)==1:
            cutpoints=np.array([],dtype=float)
        else:
            cutpoints=edges[1:-1]
        labels=np.searchsorted(cutpoints,x,side="right")
        buckets=[]
        for label in range(len(cutpoints)+1):
            bucket=np.sort(x[labels==label])
            if not len(bucket):
                raise RuntimeError("Empty bin after quantile discretisation.")
            buckets.append(bucket)
        integer=np.isclose(x,np.rint(x),rtol=0,atol=1e-8).mean()>=.995
        return cls(len(buckets),cutpoints,buckets,bool(integer))

    def encode(self,values:np.ndarray)->np.ndarray:
        return np.searchsorted(self.cutpoints,values,side="right").astype(np.int32)

    def decode(self,codes:np.ndarray,rng:np.random.Generator)->np.ndarray:
        result=np.empty(len(codes),dtype=float)
        for code in np.unique(codes):
            take=np.flatnonzero(codes==code)
            pool=self.numeric_values_by_bin[int(code)]
            if len(pool)==1:
                values=np.full(len(take),float(pool[0]))
            else:
                # Continuous interpolation of the empirical conditional
                # quantile function stays inside the fitted bin's support.
                fractional_rank=rng.uniform(0,len(pool)-1,size=len(take))
                base=np.floor(fractional_rank).astype(np.int64)
                upper=np.minimum(base+1,len(pool)-1)
                values=pool[base]+(fractional_rank-base)*(pool[upper]-pool[base])
            if self.integer_valued:
                values=np.rint(values)
            result[take]=values
        return result


class ChowLiuTabular:
    """Discrete tree distribution learned by empirical pairwise mutual information.

    This is a *statistical dependency tree*, not a causal Bayesian network.
    Continuous columns use quantile bins fitted ONLY on the training set.
    Numeric draws are sampled from smoothed within-bin empirical quantiles.
    """
    def __init__(
        self, schema:dict, n_bins:int=5, alpha:float=0.5,
        root_strategy:str="target",
    ):
        if n_bins<2 or alpha<=0:
            raise ValueError("n_bins>=2 and alpha>0 required.")
        if root_strategy not in ("target","max_information"):
            raise ValueError("Unknown root strategy.")
        self.schema=schema
        self.n_bins=int(n_bins)
        self.alpha=float(alpha)
        self.root_strategy=root_strategy
        self.columns=list(schema["all_columns"])
        self.numeric=list(schema["numerical_columns"])
        self.categories=list(schema["categorical_columns"])+[schema["target"]]
        self.numerical_bins_:dict[str,_QuantileBin]={}
        self.levels_:dict[str,list[str]]={}
        self.root_:str|None=None
        self.parents_:dict[str,str|None]={}
        self.child_order_:list[str]=[]
        self.cpts_:dict[str,np.ndarray]={}
        self.mi_matrix_:np.ndarray|None=None

    def _encoded_fit(self,frame:pd.DataFrame)->np.ndarray:
        cols=[]
        for name in self.columns:
            if name in self.numeric:
                discretiser=_QuantileBin.fit(frame[name].to_numpy(dtype=float),self.n_bins)
                self.numerical_bins_[name]=discretiser
                codes=discretiser.encode(frame[name].to_numpy(dtype=float))
                self.levels_[name]=list(map(str,range(discretiser.n_bins)))
            else:
                values=frame[name].astype(str)
                levels=sorted(values.unique().tolist())
                self.levels_[name]=levels
                mapping={x:i for i,x in enumerate(levels)}
                codes=values.map(mapping).to_numpy(dtype=np.int32)
            cols.append(codes)
        return np.column_stack(cols).astype(np.int32)

    def fit(self,frame:pd.DataFrame):
        if frame[self.columns].isna().any().any():
            raise ValueError("Missing entries not supported; prepare training data first.")
        encoded=self._encoded_fit(frame)
        n,d=encoded.shape
        weights=np.zeros((d,d),dtype=float)
        for i in range(d):
            for j in range(i+1,d):
                mi=mutual_info_score(encoded[:,i],encoded[:,j])
                weights[i,j]=weights[j,i]=float(mi)
        tree=nx.Graph()
        tree.add_nodes_from(self.columns)
        for i in range(d):
            for j in range(i+1,d):
                tree.add_edge(self.columns[i],self.columns[j],weight=float(weights[i,j]))
        maximum=nx.maximum_spanning_tree(tree,weight="weight")
        if self.root_strategy=="target":
            root=str(self.schema["target"])
        else:
            root=self.columns[int(np.argmax(weights.sum(axis=1)))]
        parents={root:None}
        queue=deque([root])
        order=[]
        while queue:
            node=queue.popleft()
            order.append(node)
            for child in sorted(maximum.neighbors(node)):
                if child not in parents:
                    parents[child]=node
                    queue.append(child)
        # Probabilities P(X_j | parent_j), Laplace/Dirichlet-smoothed.
        cpts={}
        indices={c:i for i,c in enumerate(self.columns)}
        for node in order:
            node_idx=indices[node]
            k=len(self.levels_[node])
            parent=parents[node]
            if parent is None:
                counts=np.bincount(encoded[:,node_idx],minlength=k).astype(float)
                cpts[node]=(counts+self.alpha)/(counts.sum()+self.alpha*k)
            else:
                parent_idx=indices[parent]
                kp=len(self.levels_[parent])
                counts=np.zeros((kp,k),dtype=float)
                np.add.at(counts,(encoded[:,parent_idx],encoded[:,node_idx]),1)
                counts+=self.alpha
                cpts[node]=counts/counts.sum(axis=1,keepdims=True)
        self.root_=root
        self.parents_=parents
        self.child_order_=order
        self.cpts_=cpts
        self.mi_matrix_=weights
        LOGGER.info("Chow-Liu tree fitted: %d nodes, root=%s, n=%d, edges=%s",
                    d,root,n,list(maximum.edges()))
        return self

    def sample(self,n_rows:int,seed:int)->pd.DataFrame:
        if not self.cpts_:raise RuntimeError("Fit Chow-Liu before sampling.")
        if n_rows<1:raise ValueError("n_rows must be positive.")
        rng=np.random.default_rng(seed)
        sample_codes={}
        for node in self.child_order_:
            p=self.parents_[node]
            probabilities=self.cpts_[node]
            if p is None:
                distribution=np.tile(probabilities,(n_rows,1))
            else:
                distribution=probabilities[sample_codes[p]]
            cumulative=np.cumsum(distribution,axis=1)
            u=rng.random(n_rows)
            chosen=(u[:,None]>cumulative).sum(axis=1)
            chosen=np.minimum(chosen,distribution.shape[1]-1)
            sample_codes[node]=chosen
        output={}
        for name in self.columns:
            codes=sample_codes[name]
            if name in self.numeric:
                output[name]=self.numerical_bins_[name].decode(codes,rng)
            else:
                values=np.asarray(self.levels_[name],dtype=str)[codes]
                output[name]=values.astype(int) if name==self.schema["target"] else values
        return pd.DataFrame(output,columns=self.columns)

    def structure(self)->dict:
        return {
            "root":self.root_,
            "parents":self.parents_,
            "directed_tree_edges":[[p,c] for c,p in self.parents_.items() if p is not None],
            "n_bins":self.n_bins,"smoothing":self.alpha,
            "note":"Tree encodes statistical associations, not causal relationships.",
        }


class MixedGaussianCategoricalMixture:
    """Joint finite mixture: Gaussian numeric + multinomial categorical data.

    P(x_num,x_cat) =
        sum_k pi_k Normal(x_num|mu_k,Sigma_k) *
              product_j Categorical(x_cat_j|theta_kj).

    This is a *jointly fitted* mixed-data mixture via soft EM, not simply a
    Gaussian mixture followed by independent categorical sampling. Within
    each latent component, variables are conditionally independent except
    for covariance among the numerical variables; between-component mixing
    can induce complex nonlinear and mixed-type associations.

    The model fits a StandardScaler on training numerics only. It does NOT
    enforce the original clinical variable ranges; invalid data are recorded
    as a separate evaluation dimension, rather than post-hoc clipped.
    """

    def __init__(
        self,schema:dict,
        n_components:int=4,
        covariance_type:str="full",
        reg_covar:float=1e-4,
        alpha:float=0.5,
        max_iter:int=100,
        tol:float=1e-4,
        seed:int=42,
        numeric_transform:str="standard",
    ):
        if n_components<1 or max_iter<1 or reg_covar<=0 or alpha<=0:
            raise ValueError("Require n_components>=1, max_iter>=1, reg_covar>0, alpha>0.")
        if covariance_type not in ("full","diag"):
            raise ValueError("covariance_type must be full or diag.")
        self.schema=schema
        self.n_components=n_components
        self.covariance_type=covariance_type
        self.reg_covar=float(reg_covar)
        self.alpha=float(alpha)
        self.max_iter=max_iter
        self.tol=float(tol)
        self.seed=seed
        self.columns=list(schema["all_columns"])
        self.numerical=list(schema["numerical_columns"])
        self.categorical=list(schema["categorical_columns"])+[schema["target"]]
        if numeric_transform not in ("standard","quantile_normal"):raise ValueError("Unknown numeric transform")
        self.numeric_transform=numeric_transform
        self.scaler_=None
        self.levels_:dict[str,list[str]]={}
        self.weights_:np.ndarray|None=None
        self.means_:np.ndarray|None=None
        self.covariances_:np.ndarray|None=None
        self.category_probs_:dict[str,np.ndarray]={}
        self.loglike_history_:list[float]=[]
        self.converged_:bool=False

    def _prepare_fit(self,df:pd.DataFrame):
        if df[self.columns].isna().any().any():
            raise ValueError("This baseline does not support missing training entries.")
        numeric=df[self.numerical].to_numpy(dtype=np.float64)
        if not np.isfinite(numeric).all():
            raise ValueError("Mixture model requires finite numerical values.")
        self.scaler_=QuantileTransformer(n_quantiles=min(1000,len(numeric)),output_distribution="normal",random_state=self.seed) if self.numeric_transform=="quantile_normal" else StandardScaler()
        X=self.scaler_.fit_transform(numeric)
        discrete={}
        for name in self.categorical:
            values=df[name].astype(str)
            levels=sorted(values.unique().tolist())
            self.levels_[name]=levels
            mapping={value:k for k,value in enumerate(levels)}
            discrete[name]=values.map(mapping).to_numpy(dtype=np.int64)
        return X,discrete

    def _component_log_numeric(self,X:np.ndarray)->np.ndarray:
        """Gaussian component log density on scaled numeric features."""
        from scipy.linalg import solve_triangular
        n,d=X.shape
        out=np.empty((n,self.n_components),dtype=float)
        const=d*math.log(2*math.pi)
        for k in range(self.n_components):
            diff=X-self.means_[k]
            if self.covariance_type=="diag":
                variance=np.maximum(self.covariances_[k],self.reg_covar)
                logdet=float(np.log(variance).sum())
                quadratic=(diff*diff/variance).sum(axis=1)
            else:
                covariance=self.covariances_[k]
                chol=np.linalg.cholesky(covariance)
                projected=solve_triangular(
                    chol,diff.T,lower=True,check_finite=False
                )
                quadratic=(projected*projected).sum(axis=0)
                logdet=2*float(np.log(np.diag(chol)).sum())
            out[:,k]=-.5*(const+logdet+quadratic)
        return out

    def _responsibilities(self,X,discrete):
        logp=self._component_log_numeric(X)
        logp+=np.log(np.clip(self.weights_,1e-14,None))[None,:]
        for name,codes in discrete.items():
            probs=self.category_probs_[name]
            # probs[k,l] = P(category l|mixture component k).
            logp+=np.log(np.clip(probs[:,codes].T,1e-14,None))
        normaliser=logsumexp(logp,axis=1)
        if not np.isfinite(normaliser).all():
            raise FloatingPointError("Non-finite mixture likelihood.")
        responsibilities=np.exp(logp-normaliser[:,None])
        return responsibilities,float(normaliser.sum())

    def _m_step(self,X,discrete,resp):
        n,d=X.shape
        K=self.n_components
        nk=resp.sum(axis=0)+1e-9
        weights=nk/nk.sum()
        mu=resp.T@X/nk[:,None]
        cov=np.zeros(
            (K,d,d) if self.covariance_type=="full" else (K,d),
            dtype=np.float64,
        )
        for k in range(K):
            diff=X-mu[k]
            if self.covariance_type=="full":
                cov[k]=(diff*resp[:,k,None]).T@diff/nk[k]
                cov[k].flat[::d+1]+=self.reg_covar
            else:
                cov[k]=(resp[:,k,None]*(diff**2)).sum(axis=0)/nk[k]
                cov[k]+=self.reg_covar
        probs={}
        for col,codes in discrete.items():
            nlevels=len(self.levels_[col])
            matrix=np.empty((K,nlevels),dtype=float)
            for k in range(K):
                counts=np.bincount(codes,weights=resp[:,k],minlength=nlevels)
                matrix[k]=(counts+self.alpha)/(nk[k]+self.alpha*nlevels)
            probs[col]=matrix
        self.weights_,self.means_,self.covariances_=weights,mu,cov
        self.category_probs_=probs

    def fit(self,df:pd.DataFrame,progress_callback=None):
        """Fit mixture; optional callback(step,total,loglik,elapsed,eta).

        The callback is not saved with the fitted estimator, so checkpoint
        generation remains independent of Jupyter's progress interface.
        """
        import time
        started=time.monotonic()
        X,discrete=self._prepare_fit(df)
        n=len(X)
        if n < self.n_components * 3:
            raise ValueError("Too few observations for requested mixture components.")
        rng=np.random.default_rng(self.seed)
        K=self.n_components
        if K==1:
            resp=np.ones((n,1),dtype=float)
        else:
            # Numeric-only k-means is used for INITIALISATION, not for the
            # probabilistic fit: subsequent EM uses every categorical value.
            clusters=KMeans(
                n_clusters=K,n_init=3,max_iter=100,
                random_state=self.seed,
            ).fit_predict(X)
            resp=np.full((n,K),.01/K)
            resp[np.arange(n),clusters]+=.99
        self._m_step(X,discrete,resp)
        previous=-np.inf
        self.loglike_history_=[]
        for iteration in range(1,self.max_iter+1):
            resp,loglike=self._responsibilities(X,discrete)
            if not np.isfinite(loglike):
                raise FloatingPointError("Mixture log likelihood became non-finite.")
            self.loglike_history_.append(loglike)
            if progress_callback is not None:
                elapsed=time.monotonic()-started
                eta=max(0., elapsed/iteration*(self.max_iter-iteration))
                progress_callback(iteration,self.max_iter,float(loglike),
                                  float(elapsed),float(eta))
            if iteration>1 and abs(loglike-previous)/max(1,n)<self.tol:
                self.converged_=True
                LOGGER.info("Mixed mixture converged at EM step %d, LL %.2f",
                            iteration,loglike)
                break
            if iteration>1 and loglike+1e-4 < previous:
                LOGGER.warning("Small numerical EM likelihood decrease %.3g",
                               loglike-previous)
            self._m_step(X,discrete,resp)
            previous=loglike
            if iteration==1 or iteration%10==0:
                LOGGER.info("Mixed mixture EM step %d/%d, LL=%.2f",
                            iteration,self.max_iter,loglike)
        else:
            LOGGER.warning("Mixed mixture reached max EM iterations without convergence.")
        return self

    def sample(self,n_rows:int,seed:int)->pd.DataFrame:
        if self.weights_ is None or self.scaler_ is None:
            raise RuntimeError("Fit the mixture before sampling.")
        if n_rows<1:raise ValueError("n_rows must be positive.")
        rng=np.random.default_rng(seed)
        components=rng.choice(
            self.n_components,size=n_rows,
            p=self.weights_/self.weights_.sum(),
        )
        d=len(self.numerical)
        numeric=np.empty((n_rows,d),dtype=float)
        discrete={c:np.empty(n_rows,dtype=object) for c in self.categorical}
        for k in range(self.n_components):
            rows=np.flatnonzero(components==k)
            if not len(rows):continue
            if self.covariance_type=="diag":
                z=rng.normal(
                    self.means_[k],
                    np.sqrt(self.covariances_[k]),
                    size=(len(rows),d),
                )
            else:
                z=rng.multivariate_normal(
                    self.means_[k],self.covariances_[k],
                    size=len(rows),check_valid="raise",
                )
            numeric[rows]=z
            for col in self.categorical:
                probs=self.category_probs_[col][k]
                discrete[col][rows]=rng.choice(
                    self.levels_[col],size=len(rows),p=probs,
                )
        restored=self.scaler_.inverse_transform(numeric)
        result=pd.DataFrame(restored,columns=self.numerical)
        for col in self.categorical:
            result[col]=discrete[col].astype(int) if col==self.schema["target"] else discrete[col]
        return result.loc[:,self.columns]

    def training_diagnostics(self):
        return {
            "log_likelihood":self.loglike_history_,
            "number_em_steps":len(self.loglike_history_),
            "converged":self.converged_,
            "mixture_weights":None if self.weights_ is None else self.weights_.tolist(),
            "model_assumptions":
                "Normal numeric / categorical multinomial conditional on shared latent class.",
        }
