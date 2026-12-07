import copy
import json
from pathlib import Path
import pytest
from scripts.recompute_manuscript_statistics import contrast_result, formatted_p, recompute
from scripts.research_release_prereqs import study_implementation_identity
from scripts.run_frozen_study import run_plan, validate_plan
from textrag_lab.core.manifest import execution_identity


@pytest.mark.parametrize('bad',[None,True,float('inf'),float('nan')])
def test_manuscript_contrast_rejects_bad_scores_without_reducing_pair_count(bad):
    a={'ids':['q1','q2'],'directory':Path('a'),'manifest':{'dataset':{k:'same' for k in ['dataset_id','dataset_mode','corpus_fingerprint','queries_fingerprint','qrels_fingerprint']}},'metrics':{'content_equivalence_policy':{'version':1}},'rows':[{'query_id':'q1','token_f1':1.0},{'query_id':'q2','token_f1':.5}]}
    b=copy.deepcopy(a);b['directory']=Path('b');b['rows'][1]['token_f1']=bad
    with pytest.raises(ValueError,match='Missing/non-finite'):
        contrast_result(a,b,{'metric':'token_f1'},seed=20250806,resamples=10)


def test_manuscript_contrast_rejects_reordered_pairing():
    with pytest.raises(ValueError,match='ordered query'):
        contrast_result({'ids':['q1','q2']},{'ids':['q2','q1']},{},seed=1,resamples=1)


def test_underflow_display_does_not_claim_exact_zero():
    assert formatted_p(0.)=='< 1e-12'
    assert formatted_p(1e-20)=='< 1e-12'
    assert formatted_p(.004105012)=='0.004105012'


def test_freeze_identity_catches_orchestration_and_protocol_changes(tmp_path):
    for name in ['src/textrag_lab','scripts','configs','registry']:(tmp_path/name).mkdir(parents=True)
    (tmp_path/'scripts/run_frozen_study.py').write_text('implementation=1')
    (tmp_path/'configs/iet_manuscript_statistics.yaml').write_text('bootstrap_resamples: 10000')
    before=study_implementation_identity(tmp_path)
    (tmp_path/'configs/iet_manuscript_statistics.yaml').write_text('bootstrap_resamples: 2000')
    assert study_implementation_identity(tmp_path)!=before
    (tmp_path/'configs/user_settings.yaml').write_text('private: preferences')
    after=study_implementation_identity(tmp_path)
    (tmp_path/'configs/user_settings.yaml').write_text('private: changed')
    assert study_implementation_identity(tmp_path)==after


def test_not_ready_plan_rejects_without_checkpoint_or_inference(tmp_path):
    path=tmp_path/'plan.json';path.write_text(json.dumps({'status':'NOT_READY','simulations':[{}]*10}))
    with pytest.raises(ValueError,match='PREPARED'):
        run_plan(path,tmp_path,'batch',validate_only=True)
    with pytest.raises(ValueError,match='PREPARED'):
        run_plan(path,tmp_path,'batch',execute=True)
    assert not (tmp_path/'runs').exists()


def test_plan_rejects_orchestration_drift_before_loading_assets(tmp_path):
    path=tmp_path/'plan.json';path.write_text(json.dumps({'status':'PREPARED','simulations':[{}]*10,'execution':execution_identity(),'study_implementation':{'sha256':'changed'}}))
    with pytest.raises(ValueError,match='implementation/configuration/registry'):
        validate_plan(path,tmp_path)


def test_completed_batch_rejects_wrong_plan_identity_without_inference(tmp_path):
    from scripts.validate_completed_study import validate
    path=tmp_path/'plan.json';path.write_text(json.dumps({'status':'NOT_READY','simulations':[]}))
    result=validate(path,tmp_path,'absent')
    assert result['status']=='FAIL'
    assert 'Frozen plan was NOT_READY' in result['errors']
    assert 'Batch frozen-plan identity mismatch' in result['errors']


def test_frozen_batch_cannot_resume_with_a_different_plan(tmp_path,monkeypatch):
    import scripts.run_frozen_study as frozen
    from textrag_lab.core.checkpoint import create_batch_checkpoint
    p=tmp_path/'plan.json';p.write_text('{}')
    create_batch_checkpoint(tmp_path,batch_id='bound',batch_name='test',simulations=[])
    monkeypatch.setattr(frozen,'validate_plan',lambda *a:({'simulations':[]},[]))
    monkeypatch.setattr(frozen,'run_experiment',lambda *a,**k:pytest.fail('Inference must not occur'))
    with pytest.raises(ValueError,match='bound to a different'):
        frozen.run_plan(p,tmp_path,'bound',execute=True)
