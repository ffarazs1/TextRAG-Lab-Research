import copy
import json
from pathlib import Path
import numpy as np
import pytest

from scripts.study_index_policy import apply_index_policy, verify_geometry
from textrag_lab.fingerprints import file_fingerprint
from textrag_lab.core.readiness import get_readiness_paths
from textrag_lab.core.replay import ARTIFACT_KEYS


def indexed_fixture(root):
    import torch  # Match the existing neural pipeline's runtime load order.
    import faiss
    config={'dataset_id':'squad','dataset_mode':'full','chunk_size':512,'overlap':64,'embedding_model':'sentence-transformers/all-MiniLM-L6-v2'}
    paths=get_readiness_paths(root,config)
    for k in ['corpus','queries','qrels','bm25']:
        paths[k].parent.mkdir(parents=True,exist_ok=True);paths[k].write_text('fixture\n')
    chunks=[{'chunk_id':'c1','doc_id':'d1','title':'First','text':'First passage'},{'chunk_id':'c2','doc_id':'d2','title':'Second','text':'Second passage'}]
    paths['chunk'].parent.mkdir(parents=True,exist_ok=True);paths['chunk'].write_text(''.join(json.dumps(c)+'\n' for c in chunks))
    index=faiss.IndexFlatIP(384);index.add(np.eye(2,384,dtype=np.float32));paths['faiss_index'].parent.mkdir(parents=True,exist_ok=True);faiss.write_index(index,str(paths['faiss_index']))
    paths['faiss_metadata'].write_text(json.dumps({'chunks':chunks,'chunk_fingerprint':file_fingerprint(paths['chunk']),'model_name':config['embedding_model'],'embedding_revision':'frozen-revision'}))
    manifest={'config':config,'dataset':{k+'_fingerprint':file_fingerprint(paths[k]) for k in ['corpus','queries','qrels']},'artifacts':{k:{'fingerprint':file_fingerprint(paths[ARTIFACT_KEYS[k]]),'exists':True} for k in ['chunks','bm25_index','faiss_index','faiss_metadata']}}
    inventory={'policy':'rebuild_frozen_embedding','approval_record_sha256':'approved','embedding_revision':'frozen-revision','datasets':{'squad':{'historical':{**{k:file_fingerprint(paths[k]) for k in ['corpus','queries','qrels']},**{k:manifest['artifacts'][k]['fingerprint'] for k in manifest['artifacts']}},'prospective':{k:manifest['artifacts'][k] for k in ['faiss_index','faiss_metadata']}}}}
    return paths,manifest,inventory


def test_geometry_rejects_non_normalized_vectors_and_wrong_mapping(tmp_path):
    p,_,_=indexed_fixture(tmp_path)
    import faiss
    assert verify_geometry(p['faiss_index'],p['faiss_metadata'],p['chunk'])['vector_count']==2
    index=faiss.IndexFlatIP(384);index.add(np.zeros((2,384),dtype=np.float32));faiss.write_index(index,str(p['faiss_index']))
    with pytest.raises(ValueError,match='L2 normalized'):verify_geometry(p['faiss_index'],p['faiss_metadata'],p['chunk'])
    metadata=json.loads(p['faiss_metadata'].read_text());metadata['chunks'].reverse();p['faiss_metadata'].write_text(json.dumps(metadata))
    with pytest.raises(ValueError,match='mapping mismatch'):verify_geometry(p['faiss_index'],p['faiss_metadata'],p['chunk'])


def test_index_override_preserves_original_and_checks_encoder(tmp_path):
    p,m,i=indexed_fixture(tmp_path);before=copy.deepcopy(m)
    result=apply_index_policy(m,tmp_path,i,{'embedding':{'revision':'frozen-revision'}})
    assert m==before and result is not m
    with pytest.raises(ValueError,match='encoder differs'):apply_index_policy(m,tmp_path,i,{'embedding':{'revision':'other'}})
    i['approval_record_sha256']=''
    with pytest.raises(ValueError,match='Approved prospective'):apply_index_policy(m,tmp_path,i)


def test_index_policy_rejects_corrupted_chunk_bytes(tmp_path):
    p,m,i=indexed_fixture(tmp_path);p['chunk'].write_text('changed\n')
    with pytest.raises(ValueError,match='fingerprint mismatch'):apply_index_policy(m,tmp_path,i)
