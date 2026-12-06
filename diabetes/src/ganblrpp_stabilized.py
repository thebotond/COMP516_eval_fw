#!/usr/bin/env python3
"""Versioned upstream GANBLR++ 0.1.3 stability adapter.

This is a PATCHED RESEARCH VARIANT, not a claim that the original
publication's GANBLR++ was reproduced exactly.

Addresses three observed upstream issues:
1. Nonconsecutive active Bayesian-Gaussian-mixture component labels were
   incorrectly mapped to the first K means/variances instead of the
   component labels learned by sklearn's model.
2. The discretiser was initialized with reg_covar=0, permitting near-
   singular mixture components with heavily heaped measurements.
3. The discriminator KL penalty used -log(1-p) without clipping;
   a saturated p=1 produced infinite *reported* losses.
4. The discretiser passed an integer seed afresh to each truncnorm.rvs
   call, replaying identical random sequences instead of maintaining
   a persistent RNG.
5. If measurements are recorded as integers, model-level decoding
   restores their observed measurement resolution (not clipping
   the model's generated values to clinical thresholds).

IMPORTANT limitation: The upstream GANBLR source adds a scalar discriminator
penalty to supervised cross entropy; the scalar itself has no gradient
with respect to generator parameters. Clipping stabilises the reported loss
but does not correct the upstream algorithm's adversarial-gradient design.
Consequently we explicitly label the output PATCHED and include 0-adversarial
epochs as a documented ablation. Quality must be measured independently.

Source: https://github.com/tulip-lab/ganblr (2024 package).
"""
from __future__ import annotations

import logging
import math
import sys
from typing import Any

import numpy as np
from sklearn.mixture import BayesianGaussianMixture
from sklearn.preprocessing import LabelEncoder

from arf_compat import get_ganblrpp_class

OfficialGANBLRPP=get_ganblrpp_class()

import ganblr.models.ganblrpp as ganblrpp_source
from ganblr.models.ganblr import GANBLR as OfficialGANBLR
from ganblr.utils import DataUtils, sample as subsample

LOG=logging.getLogger(__name__)


class CorrectedDMMDiscretizer(ganblrpp_source.DMMDiscritizer):
    """Minimal corrected DMM with consistent latent mode indexing."""

    def __init__(self,seed:int,n_components:int=6,
                 reg_covar:float=1e-5,measurement_rounding:bool=True,
                 decoder:str="empirical"):
        super().__init__(random_state=seed)
        params=self._DMMDiscritizer__dmm_params
        params.update({
            "n_components":int(n_components),
            "reg_covar":float(reg_covar),
            "init_params":"kmeans",
            "max_iter":400,
            "n_init":1,
        })
        self.seed=int(seed)
        self._random_state=np.random.default_rng(seed)
        self.component_label_encoders_=[]
        self.integer_measurements_=None
        self.measurement_rounding=measurement_rounding
        if decoder not in ("empirical","truncnorm"):
            raise ValueError("decoder must be empirical or truncnorm")
        self.decoder=decoder
        self.values_by_bin_=[]
        self.fit_minimum_=None
        self.fit_maximum_=None

    def fit_transform(self,x:np.ndarray)->np.ndarray:
        x=np.asarray(x,dtype=float)
        self.integer_measurements_=np.isclose(
            x,np.rint(x),rtol=0,atol=1e-8
        ).mean(axis=0)>=.999
        self.fit_minimum_=np.min(x,axis=0)
        self.fit_maximum_=np.max(x,axis=0)
        codes=super().fit_transform(x)
        # Train-only empirical within-mode-bin decoding preserves observed
        # discrete measurement resolution and avoids Gaussian tail overflow.
        # NOTE: This deliberately departs from the original truncnorm decoder.
        self.values_by_bin_=[]
        for i in range(x.shape[1]):
            self.values_by_bin_.append({
                int(code):np.asarray(x[codes[:,i]==code,i],dtype=float)
                for code in np.unique(codes[:,i])
            })
        return codes

    def _DMMDiscritizer__internal_fit(self,x):
        self._DMMDiscritizer__dmms.clear()
        self._DMMDiscritizer__arr_mu.clear()
        self._DMMDiscritizer__arr_sigma.clear()
        self.component_label_encoders_.clear()
        codes=[]
        for i in range(x.shape[1]):
            dmm=BayesianGaussianMixture(
                **self._DMMDiscritizer__dmm_params
            )
            # Numeric fitting is done using THIS fitted seed, not the
            # held-out real TEST data.
            raw=dmm.fit_predict(x[:,i:i+1])
            enc=LabelEncoder().fit(raw)
            contiguous=enc.transform(raw).astype(int)
            original_components=enc.classes_.astype(int)
            # Upstream incorrectly used means_[:nactive]. This is only
            # correct when active raw mode IDs are exactly 0..nactive-1.
            means=dmm.means_[original_components].reshape(-1)
            sigmas=np.sqrt(
                np.clip(dmm.covariances_[original_components].reshape(-1),
                        self._DMMDiscritizer__dmm_params["reg_covar"],None)
            )
            self._DMMDiscritizer__dmms.append(dmm)
            self._DMMDiscritizer__arr_mu.append(means)
            self._DMMDiscritizer__arr_sigma.append(sigmas)
            self.component_label_encoders_.append(enc)
            codes.append(contiguous)
        return codes

    def transform(self,x)->np.ndarray:
        scaled=self._DMMDiscritizer__scaler.transform(
            np.asarray(x,dtype=float)
        )
        mode_arrays=[]
        for j,dmm in enumerate(self._DMMDiscritizer__dmms):
            original=dmm.predict(scaled[:,j:j+1])
            enc=self.component_label_encoders_[j]
            active=enc.classes_
            # A component unseen in training may be activated for
            # unusual values; assign nearest supported fitted mean.
            unknown=~np.isin(original,active)
            if np.any(unknown):
                supported_means=dmm.means_[active].ravel()
                substitute=np.argmin(
                    abs(scaled[unknown,j,None]-supported_means[None,:]),
                    axis=1
                )
                original[unknown]=active[substitute]
            mode_arrays.append(enc.transform(original))
        return self._DMMDiscritizer__internal_transform(scaled,mode_arrays)

    def inverse_transform(self,codes,verbose=0)->np.ndarray:
        # Persistent RNG avoids repeating the same sequence for every
        # truncnorm call. Discrete model bin draws are not modified.
        codes=np.asarray(codes,dtype=int)
        if self.decoder=="truncnorm":
            result=super().inverse_transform(codes,verbose=verbose)
        else:
            result=np.empty(codes.shape,dtype=float)
            for j,pools in enumerate(self.values_by_bin_):
                available=np.array(sorted(pools),dtype=int)
                for code in np.unique(codes[:,j]):
                    indices=np.flatnonzero(codes[:,j]==code)
                    # An unseen valid code may be sampled from the
                    # smoothed BN. Use its nearest occupied train bin.
                    key=int(code)
                    if key not in pools:
                        key=int(available[np.argmin(abs(available-key))])
                    pool=pools[key]
                    result[indices,j]=self._random_state.choice(
                        pool,size=len(indices),replace=True
                    )
        if self.measurement_rounding and self.integer_measurements_ is not None:
            for i,is_integer in enumerate(self.integer_measurements_):
                if is_integer:
                    result[:,i]=np.rint(result[:,i])
        return result

    def metadata(self)->dict:
        return {
            "n_components":self._DMMDiscritizer__dmm_params["n_components"],
            "regularization":self._DMMDiscritizer__dmm_params["reg_covar"],
            "integer_measurements":self.integer_measurements_.tolist()
               if self.integer_measurements_ is not None else None,
            "component_counts":[len(x.classes_)
                  for x in self.component_label_encoders_],
            "measurement_rounding":self.measurement_rounding,
            "decoder":self.decoder,
            "bounds_enforced":False,
            "support_is_training_values":self.decoder=="empirical",
        }


class StabilizedGANBLR(OfficialGANBLR):
    """Original GANBLR sampling model, with clipped scalar training loss.

    Maintains the original warmup/generator sampling code paths, but
    avoids numerical infinity in loss reporting. See module caveats:
    upstream scalar GAN loss has no gradient w.r.t generator parameters.
    """

    def __init__(self):
        super().__init__()
        self.native_epoch_diagnostics_=[]
        self.warmup_epochs_=None
        self.calibrated_cpds_=None
        self.calibrated_model_=None
        self.calibration_note_=None

    def fit(self,x,y,k=0,batch_size=128,epochs=3,warmup_epochs=10,verbose=0):
        import tensorflow as tf
        x=self._ordinal_encoder.fit_transform(x)
        y=self._label_encoder.fit_transform(y).astype(int)
        d=DataUtils(x,y)
        self._d=d
        self.k=int(k)
        self.batch_size=int(batch_size)
        self.epochs=int(epochs)
        self.warmup_epochs_=int(warmup_epochs)
        self._warmup_run(warmup_epochs,verbose=0)
        if int(epochs)==0:
            LOG.info("GANBLR++ warmup-only ablation (no adversarial epochs).")
            return self
        synthetic=self._sample(verbose=0)
        labels=np.hstack([np.ones(d.data_size),np.zeros(d.data_size)])
        self.native_epoch_diagnostics_=[]
        for i in range(int(epochs)):
            examples=np.vstack([x,synthetic[:,:-1]])
            disc_x,disc_y=subsample(examples,labels,frac=.8)
            discriminator=self._discrim()
            history=discriminator.fit(
                disc_x,disc_y,batch_size=batch_size,epochs=1,verbose=0
            ).history
            fake_probability=np.asarray(
                discriminator.predict(x,verbose=0),
                dtype=float
            )
            eps=1e-6
            fake_probability=np.clip(fake_probability,eps,1-eps)
            scalar_kl=float(-np.log1p(-fake_probability).mean())
            gen_history=self._run_generator(loss=scalar_kl).history
            synthetic=self._sample(verbose=0)
            g_loss=float(gen_history["loss"][0])
            d_loss=float(history["loss"][0])
            LOG.info(
                "GANBLR++ patched epoch %d/%d: G_loss %.5f "
                "D_loss %.5f KL scalar %.5f",
                i+1,epochs,g_loss,d_loss,scalar_kl
            )
            if not np.isfinite([g_loss,d_loss,scalar_kl]).all():
                raise FloatingPointError(
                    "Nonfinite GANBLR++ patched training loss. Reject fit."
                )
            self.native_epoch_diagnostics_.append({
                "epoch":i+1,"g_loss":g_loss,"d_loss":d_loss,
                "discriminator_scalar_penalty":scalar_kl,
                "g_accuracy":float(gen_history["accuracy"][0]),
                "d_accuracy":float(history["accuracy"][0]),
            })
        return self


    def calibrate_cpds(self,blend_native:float=.1,alpha:float=2.0):
        """Calibrate the BN's native feature CPTs to train-only frequencies.

        The original upstream code constrains discriminative logistic
        coefficients but does NOT guarantee correct class-conditional
        generative feature marginals. This calibration adds a generative
        likelihood component at the CPT level.

        theta = blend_native * theta_original +
                (1-blend_native) * theta_empirical.

        theta_empirical uses a class-conditional backoff prior in sparse
        parent cells, with Dirichlet alpha pseudo-observations.

        This is a RESEARCH VARIANT, not vanilla GANBLR++.
        """
        from pgmpy.models import DiscreteBayesianNetwork
        from pgmpy.factors.discrete import TabularCPD
        from pgmpy.sampling import BayesianModelSampling

        if not (0.<=blend_native<=1.) or alpha<=0:
            raise ValueError("Require 0<=blend_native<=1 and alpha>0")
        d=self._d
        kd=d._kdbe
        X=np.asarray(d.x,dtype=int)
        y=np.asarray(d.y,dtype=int)
        cards=np.asarray(d.feature_uniques,dtype=int)
        if not all(kd.high_order_feature_uniques_):
            raise RuntimeError("Missing trained kDB features.")
        # Reproduce the native upsteam BN emission weights, then mix with
        # train-derived (regularized) conditional frequencies.
        native_raw=np.asarray(self._GANBLR__gen_weights[0],dtype=float)
        native_raw=np.exp(native_raw-np.max(native_raw,axis=0,keepdims=True))
        boundaries=np.cumsum([0]+kd.constraints_.tolist())
        probability_blocks=[
            native_raw[boundaries[i]:boundaries[i+1]]
            for i in range(len(boundaries)-1)
        ]
        probability_blocks=[
            value/np.maximum(value.sum(axis=0,keepdims=True),1e-12)
            for value in probability_blocks
        ]
        probability_matrix=np.vstack(probability_blocks)
        boundaries=np.cumsum([0]+kd.high_order_feature_uniques_)
        original_cpds=[]
        for j,(have_value,start,end) in enumerate(zip(
            kd.have_value_idxs_,boundaries[:-1],boundaries[1:]
        )):
            probs=probability_matrix[start:end,:]
            active=have_value.ravel()
            repeated=np.hstack([active]*d.num_classes)
            flattened=np.zeros(len(repeated),dtype=float)
            flattened[repeated]=probs.T.ravel()
            table=flattened.reshape(-1,int(cards[j])).T
            sums=table.sum(axis=0)
            table[:,sums==0]=1./cards[j]
            table[:,sums>0]/=sums[sums>0]
            original_cpds.append(table)

        graph=DiscreteBayesianNetwork([
            (str(i),str(j)) for i,j in kd.edges_
        ])
        yname=str(d.num_features)
        graph.add_node(yname)
        cpts={}
        for j in range(d.num_features):
            deps=list(kd.dependencies_[j])
            dims=[int(d.num_classes),*[int(cards[k]) for k in deps]]
            nparent=int(np.prod(dims))
            parent_codes=np.ravel_multi_index(
                tuple([y,*[X[:,k] for k in deps]]),dims=dims
            )
            counts=np.zeros((int(cards[j]),nparent),dtype=float)
            np.add.at(counts,(X[:,j],parent_codes),1.)
            by_class=np.zeros((int(cards[j]),d.num_classes),dtype=float)
            for clazz in range(d.num_classes):
                by_class[:,clazz]=np.bincount(
                    X[y==clazz,j],minlength=cards[j]
                )
                by_class[:,clazz]=(by_class[:,clazz]+1.)/(
                    by_class[:,clazz].sum()+cards[j]
                )
            priors=by_class[:,np.arange(nparent)//int(
                np.prod(dims[1:]) if len(dims)>1 else 1
            )]
            empirical=(counts+alpha*priors)/(
                counts.sum(axis=0,keepdims=True)+alpha
            )
            upstream=original_cpds[j]
            if upstream.shape!=empirical.shape:
                raise ValueError(
                    f"Wrong native CPT shape {j}: "
                    f"{upstream.shape} vs {empirical.shape}"
                )
            calibrated=(blend_native*upstream+
                        (1.-blend_native)*empirical)
            calibrated/=calibrated.sum(axis=0,keepdims=True)
            cpts[str(j)]=TabularCPD(
                str(j),int(cards[j]),calibrated,
                evidence=[yname,*[str(k) for k in deps]],
                evidence_card=dims,
            )
        base_class=(d.class_counts/d.data_size).reshape(-1,1)
        graph.add_cpds(
            TabularCPD(yname,d.num_classes,base_class),*cpts.values()
        )
        graph.check_model()
        self.calibrated_cpds_=cpts
        self.calibrated_model_=graph
        self.calibration_note_={
            "blend_native":blend_native,
            "dirichlet_alpha":alpha,
            "prior":"class-marginal Dirichlet backoff",
            "source":"training records in GANBLR model only",
            "conditional_coverage":
                "All kDB parent combinations with data-backed backoff",
            "NOT_original_GANBLRPP":True,
        }
        LOG.info(
            "Calibrated %d feature CPTs (native blend %.2f, alpha %.2f)",
            len(cpts),blend_native,alpha
        )
        return self

    def _sample(self,size=None,verbose=0):
        if self.calibrated_model_ is None:
            return super()._sample(size=size,verbose=verbose)
        from pgmpy.sampling import BayesianModelSampling
        n=self._d.data_size if size is None else int(size)
        frame=BayesianModelSampling(
            self.calibrated_model_
        ).forward_sample(size=n,show_progress=verbose>0)
        cols=[str(i) for i in range(self._d.num_features+1)]
        return frame[cols].to_numpy(dtype=int)


class StabilizedGANBLRPP(OfficialGANBLRPP):
    """GANBLR++ patched adapter with explicit experiment metadata."""

    def __init__(self,numerical_columns:list[int],seed:int=42,
                 n_components:int=6,reg_covar:float=1e-5,
                 measurement_rounding:bool=True,
                 native_blend:float=.1,alpha:float=2.0,
                 decoder:str="empirical"):
        super().__init__(numerical_columns,random_state=seed)
        self._GANBLRPP__discritizer=CorrectedDMMDiscretizer(
            seed,n_components,reg_covar,measurement_rounding,decoder
        )
        self._GANBLRPP__ganblr=StabilizedGANBLR()
        self.native_blend=float(native_blend)
        self.alpha=float(alpha)
        self.seed=int(seed)
        self._experiment_meta={
            "method":"GANBLR++ 0.1.3 patched research adapter",
            "upstream_version":"0.1.3",
            "patch":["DMM mode labels","DMM regularisation",
                     "persistent decoder random stream",
                     "numeric measurement rounding",
                     "clipped discriminator scalar loss",
                     "empirical generative CPT regularisation",
                     "optional empirical within-bin decoder"],
            "upstream_algorithm_caveat":
                "Discriminator penalty scalar has no gradient through "
                "the discrete BN sampler; do not claim exact adversarial "
                "training equivalence to GANBLR++ theory.",
            "is_original_implementation":False,
        }

    def fit(self,x,y,k=0,batch_size=128,epochs=3,warmup_epochs=10,
            verbose=0):
        super().fit(
            np.asarray(x,dtype=float).copy(),
            np.asarray(y).copy(),
            k=k,batch_size=batch_size,
            epochs=epochs,warmup_epochs=warmup_epochs,verbose=verbose
        )
        self._GANBLRPP__ganblr.calibrate_cpds(
            blend_native=self.native_blend,alpha=self.alpha
        )
        return self

    def sample_with_seed(self,n:int,seed:int)->np.ndarray:
        # Original BN sampler uses global NumPy RNG; discretiser uses
        # persistent generator. Seed both for reproducibility across
        # freshly loaded checkpoints while still changing across seeds.
        np.random.seed(int(seed)%(2**32-1))
        self._GANBLRPP__discritizer._random_state=np.random.default_rng(seed)
        return self.sample(size=n,verbose=0)

    def diagnostics(self)->dict:
        decoder=self._GANBLRPP__discritizer
        engine=self._GANBLRPP__ganblr
        return {
            **self._experiment_meta,
            "discretizer":decoder.metadata(),
            "calibration":engine.calibration_note_,
            "epoch_diagnostics":engine.native_epoch_diagnostics_,
            "num_classes":engine._d.num_classes,
            "network_k":engine.k,
            "warmup_epochs":engine.warmup_epochs_,
            "adversarial_epochs":engine.epochs,
        }
