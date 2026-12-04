"""Materialize anonymous dev panels from actual complete captures only."""
import json,random,hashlib,time,os
from pathlib import Path
from experiments.qwen3_bonus.common import ROOT,sha256
root=ROOT/'artifacts/perm-grpo-20261024/evaluation-final';out=root/'blind-test';out.mkdir(exist_ok=True)
cases=[json.loads(x) for x in (root.parent/'data/response_test.jsonl').read_text().splitlines()]
variants=['base','grpo32','current','perm_grpo']
rng=random.Random(3407);recheck=set()
for comparison in ['current','base','grpo32']:
 originals=[]
 for case in sorted(cases,key=lambda r:r['id']):
  rng.getrandbits(128);order=[0,1];rng.shuffle(order);originals.append(case['id'])
 for cid in rng.sample(originals,round(len(originals)*.2)):
  rng.getrandbits(128);recheck.add(cid)
rule=json.loads((root/'blind-dev/worker-0-original-00.json').read_text())['rubric']
plan=[]
for start in range(0,len(cases),8):
 plan.append({'name':f'original-{start//8:02d}','worker':(start//8)%3,'recheck':False,'ids':[r['id'] for r in cases[start:start+8]]})
for worker in range(3):
 selected=[r['id'] for i,r in enumerate(cases) if r['id'] in recheck and ((i//8)%3+1)%3==worker]
 for start in range(0,len(selected),8):plan.append({'name':f'recheck-{worker}-{start//8}','worker':worker,'recheck':True,'ids':selected[start:start+8]})
private={};deadline=time.monotonic()+2400
while True:
 p=root/'test/captures.jsonl';captures=[json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
 index={(r['id'],r['variant']):r for r in captures}
 for job in plan:
  target=out/f'worker-{job["worker"]}-{job["name"]}.json'
  if target.exists():continue
  if not all((cid,v) in index for cid in job['ids'] for v in variants):continue
  panels=[]
  for cid in job['ids']:
   case=next(r for r in cases if r['id']==cid)
   opaque=hashlib.sha256((job['name']+cid).encode()).hexdigest()[:16]
   order=variants.copy();random.Random(3407+int(opaque,16)).shuffle(order)
   answers={chr(65+i):index[cid,v]['response'] for i,v in enumerate(order)}
   private[opaque]={'case_id':cid,'recheck':job['recheck'],'worker':job['worker'],'variants':{chr(65+i):v for i,v in enumerate(order)},'job':target.name}
   panels.append({'id':opaque,'prompt':case['prompt'],'constraints':case['constraints'],'requirements':case['requirements'],'answers':answers})
  target.write_text(json.dumps({'rubric':rule,'panels':panels},ensure_ascii=False,indent=2))
  print('Prepared',target.name,flush=True)
 # Keys are separate and private; reviewers are explicitly forbidden from reading them.
 key=out/'assignment.private.json'
 fd=os.open(key,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
 with os.fdopen(fd,'w') as stream:json.dump({'jobs':plan,'panels':private,'planned_recheck_cases':sorted(recheck)},stream,ensure_ascii=False,indent=2)
 if all((out/f'worker-{j["worker"]}-{j["name"]}.json').exists() for j in plan):
  (out/'PREPARATION_COMPLETE.json').write_text(json.dumps({'jobs':len(plan),'panels':len(private),'capture_sha256':sha256(p)}));break
 if time.monotonic()>deadline:raise TimeoutError('Blind panel preparation timeout')
 time.sleep(10)
