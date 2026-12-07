#!/usr/bin/env python3
"""Read-only tracked/history/nested-archive privacy inventory; never emit secrets.

All reachable Git blobs and current tracked bytes are scanned. Ignored runtime
assets are inventoried by path/size, not published. No extraction or pickle load.
"""
import argparse
import collections
import hashlib
import io
import json
import re
import subprocess
import tarfile
import zipfile
from pathlib import Path

TOKEN=re.compile(rb'(?:sk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)')
CREDENTIAL=re.compile(rb'''(?im)["']?(?:api[_-]?key|access[_-]?token|auth[_-]?token|password|secret[_-]?key)["']?\s*[:=]\s*["']([^\r\n"']{8,})["']''')
PRIVATE=re.compile(rb'/(?:Users|home|private/tmp|tmp|var/folders)/[^\s"<>]+')
ENDPOINT=re.compile(rb'https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0|10\.\d+\.\d+\.\d+|192\.168\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+|[^\s/:]+\.local)(?=[:/\s"\x27]|$)')
CREDURL=re.compile(rb'https?://[^\s/:@]+:[^\s/@]+@')
MAX_MEMBER=256*1024*1024


def scan(name, data, depth=0):
    found=[]; categories=[];leaf=Path(name).name
    fixture='/tests/' in '/'+name or '/scripts/smoke_test_' in '/'+name
    credential_hits=len(TOKEN.findall(data))+len(CREDURL.findall(data))
    assignments=CREDENTIAL.findall(data)
    # Placeholders, environment lookups and explicit synthetic fixtures are not live credentials.
    suspicious=[v for v in assignments if not any(x in v.lower() for x in (b'example',b'fixture',b'placeholder',b'dummy',b'fake',b'getenv',b'os.environ',b'your_',b'your-',b'not-a-',b'<redacted>',b'redacted'))]
    if credential_hits:categories.append('SYNTHETIC_CREDENTIAL_PATTERN_REVIEW' if fixture else 'CREDENTIAL_PATTERN_REVIEW')
    if suspicious:categories.append('SYNTHETIC_CREDENTIAL_ASSIGNMENT_REVIEW' if fixture else 'CREDENTIAL_ASSIGNMENT_REVIEW')
    if PRIVATE.search(data):categories.append('PERSONAL_MACHINE_PATHS')
    if ENDPOINT.search(data):categories.append('LOCAL_OR_PRIVATE_ENDPOINT')
    if leaf in {'user_settings.yaml','.env','.env.local'} or leaf.endswith(('.pem','.key')):categories.append('PRIVATE_SETTINGS_OR_KEY_FILE')
    if leaf=='.DS_Store' or any(p in {'.venv','__pycache__','.pytest_cache','.mypy_cache','htmlcov'} for p in Path(name).parts):categories.append('UNNECESSARY_OS_OR_CACHE_FILE')
    if name.endswith(('.pkl','.pickle')):categories.append('EXECUTABLE_SERIALIZATION')
    if name.endswith(('.safetensors','.gguf','.pt','.pth','.onnx')):categories.append('MODEL_WEIGHT_REVIEW')
    if re.search(r'(?:^|/)(?:datasets|chunks|indexes)/',name):categories.append('THIRD_PARTY_DATA_OR_DERIVED_INDEX')
    if re.search(r'(?:^|/)(?:runs|evidence)/',name):categories.append('RESEARCH_OUTPUT_OR_ENVIRONMENT_RECORD')
    if categories:found.append({'path':name,'categories':categories,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'credential_pattern_count':credential_hits,'credential_assignment_review_count':len(suspicious)})
    archive=leaf.endswith(('.zip','.whl','.tar.gz','.tgz','.tar')) or data[:4]==b'PK\x03\x04'
    if archive:
        if depth>=8:
            found.append({'path':name,'categories':['ARCHIVE_DEPTH_LIMIT_UNINSPECTED']});return found
        try:
            stream=io.BytesIO(data); expanded=0
            if zipfile.is_zipfile(stream):
                with zipfile.ZipFile(stream) as z:
                    for member in z.infolist():
                        if member.is_dir():continue
                        expanded+=member.file_size
                        if member.file_size>MAX_MEMBER or expanded>2*1024**3:
                            found.append({'path':name+'!/'+member.filename,'categories':['ARCHIVE_SIZE_LIMIT_UNINSPECTED']});continue
                        found.extend(scan(name+'!/'+member.filename,z.read(member),depth+1))
            else:
                stream.seek(0)
                with tarfile.open(fileobj=stream) as t:
                    for member in t:
                        if not member.isfile():
                            if member.issym() or member.islnk():found.append({'path':name+'!/'+member.name,'categories':['ARCHIVE_LINK_REVIEW']})
                            continue
                        expanded+=member.size
                        if member.size>MAX_MEMBER or expanded>2*1024**3:
                            found.append({'path':name+'!/'+member.name,'categories':['ARCHIVE_SIZE_LIMIT_UNINSPECTED']});continue
                        found.extend(scan(name+'!/'+member.name,t.extractfile(member).read(),depth+1))
        except Exception as exc:found.append({'path':name,'categories':['ARCHIVE_READ_ERROR'],'error_type':type(exc).__name__})
    return found


def audit(root, output):
    def git(*args):return subprocess.check_output(['git',*args],cwd=root)
    objects=git('rev-list','--objects','--all').decode().splitlines()
    inventory=subprocess.run(['git','cat-file','--batch-check=%(objectname) %(objecttype) %(objectsize)'],cwd=root,input='\n'.join(s.split(' ',1)[0] for s in objects)+'\n',text=True,capture_output=True,check=True).stdout.splitlines()
    names={s.split(' ',1)[0]:s.split(' ',1)[1] for s in objects if ' ' in s}
    findings=[];blob_count=0;total=0
    reader=subprocess.Popen(['git','cat-file','--batch'],cwd=root,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    for line in inventory:
        oid,kind,size=line.split();size=int(size)
        if kind!='blob':continue
        blob_count+=1;total+=size
        reader.stdin.write((oid+'\n').encode());reader.stdin.flush();header=reader.stdout.readline();data=reader.stdout.read(size);assert reader.stdout.read(1)==b'\n'
        matches=scan(names.get(oid,oid),data)
        if matches:
            commits=git('log','--all','--format=%H','--find-object='+oid).decode().splitlines()
            for row in matches:row.update(scope='reachable_git_history',blob_oid=oid,affected_commit_references=commits)
            findings.extend(matches)
    reader.stdin.close();reader.wait()
    tracked=[p.decode() for p in git('ls-files','-z').split(b'\0') if p]
    for name in tracked:
        path=root/name
        if path.is_file():
            rows=scan(name,path.read_bytes())
            for r in rows:r.update(scope='current_tracked',commit_reference=git('rev-parse','HEAD').decode().strip())
            findings.extend(rows)
    runtime=[]
    for category in ['datasets','chunks','indexes','runs','dist','.venv']:
        paths=[p for p in (root/category).rglob('*') if p.is_file()] if (root/category).exists() else []
        runtime.append({'path':category,'file_count':len(paths),'bytes':sum(p.stat().st_size for p in paths),'redistribution':'EXCLUDE from software; separate licensing/privacy review required'})
    result={'head':git('rev-parse','HEAD').decode().strip(),'scope':'All current tracked bytes and all blobs reachable from local Git refs, recursively including nested archives. Ignored runtime assets inventoried, not full content scanned. Unreachable/dangling objects, remote-only refs, encrypted archives and credential-provider validity are outside scope. No values printed or credentials tested.','tracked_files':len(tracked),'reachable_blobs':blob_count,'reachable_blob_bytes':total,'findings':findings,'category_counts':dict(collections.Counter(c for r in findings for c in r['categories'])),'local_runtime_inventory':runtime,'recommendation':'B: separate sanitized public source repository; retain development history privately. Do not publish this private evidence directory as-is.','confirmed_live_credentials':'NONE ESTABLISHED; credential patterns/assignments require contextual review, not proof of validity.'}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:result[k] for k in ['tracked_files','reachable_blobs','category_counts','confirmed_live_credentials']}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.project_root,a.output)
