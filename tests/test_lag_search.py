"""Regression tests derived from the historical scorer audit and known delays."""
import numpy as np
import pandas as pd
import pytest

from mate.lag import (_lag_similarity, cross_omics_lag_analysis,
                      continuous_cross_omics_lag_analysis)


def descriptor(identifier, values, times=None):
    times=list(range(len(values))) if times is None else times
    return pd.DataFrame([dict(ID=identifier,StateID=identifier+'::Treatment',Condition='Treatment',
        TrajectoryMetric='delta',TrajectoryMode='reference',Pattern='annotation_only',
        **{f'T{i+1}_{t}':v for i,(t,v) in enumerate(zip(times,values))})])


def discrete(tmp_path,r,m,**kwargs):
    return cross_omics_lag_analysis(descriptor('RNA',r),descriptor('MET',m),str(tmp_path/'result'),
                                    save_top_pairs=False,**kwargs)[0].iloc[0]


def continuous(tmp_path,r,m,times=None,lag_max=1,lag_step=1,save_candidates=False,**kwargs):
    times=np.arange(len(r),dtype=float) if times is None else np.asarray(times,float)
    grid=np.arange(times[0],times[-1]+.5,1.) if times[-1]-times[0]<10 else np.arange(times[0],times[-1]+.5,3.)
    def long(identifier,values):
        return pd.DataFrame(dict(StateID=identifier+'::Treatment',Time=grid,RegularGridPoint=True,
            ObservedTimepoint=np.isin(grid,times),PredictedResponse=np.interp(grid,times,values),
            ObservedResponse=np.interp(grid,times,values)))
    rd,md=descriptor('RNA',r,times),descriptor('MET',m,times)
    return continuous_cross_omics_lag_analysis(long('RNA',r),long('MET',m),rd,md,
        rd.rename(columns={'Pattern':'Unused'}),md.rename(columns={'Pattern':'Unused'}),
        str(tmp_path/'result'),lag_max,lag_step,1.,'transcript_leads',50,0.,
        save_top_pairs=False,save_candidates=save_candidates,**kwargs)[0].iloc[0]


def test_aligned_window_centering_rejects_matching_low_segments():
    r=np.array([10,1,.9,.8,.7,.6]);m=np.array([.1,.2,.3,.4,.5,10])
    # Both cropped vectors are below their full-profile means, but one falls
    # while the other rises. The historical cropped cosine was spuriously high.
    score,_,n=_lag_similarity(r,m,-1)
    assert n==5
    assert score==pytest.approx(-1.)
    # An unaligned anchor must not influence the score of the aligned window.
    r[0]=1000;m[-1]=1000
    assert _lag_similarity(r,m,-1)[0]==pytest.approx(-1.)


def test_tomato_counterexample_is_not_a_positive_two_point_lag(tmp_path):
    r=[.691106,.144069,.098010];m=[.085005,.162661,.757329]
    score,_,n=_lag_similarity(r,m,-1)
    assert n==2 and np.isnan(score)
    row=discrete(tmp_path,r,m,lag_direction='both',search_mode='exhaustive')
    assert row.BestLagSteps==0
    assert row.BestLagSimilarity<0
    assert row.AssociationStatus=='No_positive_association'
    assert row.LagAnalysisStatus=='Insufficient_overlap_or_variation'
    assert row.NTestedLags==5  # zero and ±1/±2: no scalar correlation at ±2
    assert row.NValidNonzeroLags==0


def test_known_rna_leading_delay_is_recovered(tmp_path):
    row=discrete(tmp_path,[0,1,3,1,0,0],[0,0,1,3,1,0],max_lag_steps=2)
    assert row.BestLagSteps==1
    assert row.BestLagSimilarity==pytest.approx(1.)
    assert row.AssociationStatus=='Lag_candidate'
    assert row.SimilarityGain>0
    assert row.NAlignedTimepoints==5


def test_metabolite_leading_delay_requires_bidirectional_mode(tmp_path):
    r=[0,0,1,3,1,0];m=[0,1,3,1,0,0]
    default=discrete(tmp_path,r,m)
    assert default.BestLagSteps>=0
    bidirectional=discrete(tmp_path,r,m,lag_direction='both')
    assert bidirectional.BestLagSteps==-1
    assert bidirectional.BestLagSimilarity==pytest.approx(1.)


def test_synchronous_first_retains_baseline_but_exhaustive_can_search(tmp_path):
    r=np.arange(8.);m=np.r_[0,r[:-1]]
    first=discrete(tmp_path,r,m)
    assert first.Similarity_Lag0>.8
    assert first.BestLagSteps==0
    assert first.NTestedLags==1
    assert first.LagAnalysisStatus=='Skipped_synchronous'
    exhaustive=discrete(tmp_path,r,m,search_mode='exhaustive')
    assert exhaustive.BestLagSteps==1
    assert exhaustive.BestLagSimilarity==pytest.approx(1.)
    strict=discrete(tmp_path,r,m,synchronous_threshold=1.)
    assert strict.LagAnalysisStatus=='Evaluated'


@pytest.mark.parametrize('value',[1.,.1])
def test_constant_and_two_point_profiles_remain_in_all_pairs(tmp_path,value):
    constant=discrete(tmp_path,[value]*4,[1,2,3,4])
    assert constant.AssociationStatus=='Insufficient_information'
    assert np.isnan(constant.BestLagSteps)
    two=discrete(tmp_path,[1,2],[2,4])
    assert two.AssociationStatus=='Insufficient_information'
    assert np.isnan(two.BestLagSimilarity)
    modeled=continuous(tmp_path,[value]*6,[1,2,3,4,5,6])
    assert modeled.AssociationStatus=='Insufficient_information'
    assert np.isnan(modeled.BestLagRaw)
    assert np.isnan(modeled.BestContinuousSimilarity)


def test_missing_values_are_paired_before_normalization():
    score,_,n=_lag_similarity(np.array([1,np.nan,3,4]),np.array([2,100,6,8]),0)
    assert n==3 and score==pytest.approx(1.)


@pytest.mark.parametrize('threshold',[0,-.1,1.1,np.nan])
def test_invalid_synchronous_threshold_fails_before_writing(tmp_path,threshold):
    with pytest.raises(ValueError,match='synchronous_similarity_threshold'):
        discrete(tmp_path,[0,1,2],[0,1,2],synchronous_threshold=threshold)
    assert not (tmp_path/'result_cross_omics_lag_all_pairs.csv').exists()


def test_continuous_known_delay_and_measured_support(tmp_path):
    row=continuous(tmp_path,[0,1,3,1,0,0],[0,0,1,3,1,0])
    assert row.BestContinuousLagTime==1
    assert row.BestContinuousSimilarity==pytest.approx(1.)
    assert row.BestLagSupported==1
    assert row.RawObservedTimepointSupport==5
    assert row.LagSupportStatus=='Supported_lag_candidate'


def test_continuous_synchronous_first_does_not_silently_search(tmp_path):
    r=np.arange(8.);m=np.r_[0,r[:-1]]
    row=continuous(tmp_path,r,m,save_candidates=True)
    assert row.LagAnalysisStatus=='Skipped_synchronous'
    assert row.BestContinuousLagTime==0
    audit=pd.read_csv(tmp_path/'result_continuous_lag_candidates.csv')
    assert audit.Lag.tolist()==[0.]
    searched=continuous(tmp_path,r,m,search_mode='exhaustive')
    assert searched.BestContinuousLagTime==1


def test_continuous_bounds_and_scalar_endpoint_are_explicit(tmp_path):
    row=continuous(tmp_path,[.691,.144,.098],[.085,.163,.757],times=[12,24,48],
                   lag_max=36,lag_step=3,save_candidates=True)
    audit=pd.read_csv(tmp_path/'result_continuous_lag_candidates.csv')
    assert audit.Lag.min()==0 and audit.Lag.max()==36
    endpoint=audit[audit.Lag.eq(36)].iloc[0]
    assert np.isnan(endpoint.Similarity)
    assert not endpoint.Eligible
    assert row.AssociationStatus=='No_positive_association'
    assert not audit.Eligible.any()  # model points do not become measured support
    continuous(tmp_path,[0,1,3,1,0,0],[0,0,1,3,1,0],lag_max=5,lag_step=3,
               save_candidates=True,search_mode='exhaustive')
    assert pd.read_csv(tmp_path/'result_continuous_lag_candidates.csv').Lag.max()==3
