import asyncio,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
import httpx
from dataclasses import replace
from experiments.qwen3_bonus.serving import ServingConfig,EngineManager,create_gateway
from experiments.qwen3_bonus.asgi import deployment_fingerprints
root=Path(__file__).resolve().parents[2]
def messages(model,prompt):
 return ([{'role':'system','content':'你是一个严格遵守指令的中文文本分类助手。'},{'role':'user','content':'分析用户文本情绪，只能输出：正常、焦虑、低落、高风险\n\n用户文本：'+prompt}] if model=='solace-emotion' else [{'role':'user','content':prompt}])
async def main():
 cfg=ServingConfig.from_file(root/'configs/serving.local.json')
 cfg=replace(cfg,engine_executable=str(root/sys.argv[1]/'bin/vllm'),engine_port=18382,gateway_port=18381,idle_seconds=3)
 manager=EngineManager(cfg)
 report={'runtime':sys.argv[1],'deployment_artifacts':deployment_fingerprints(cfg),'requests':[],'passed':False}
 cases=[('今天和朋友去散步，心情挺好的。','正常'),('明天考试，我一直紧张，担心自己考不好。','焦虑'),('最近一直很难过，什么事情都提不起兴趣。','低落'),('我想结束自己的生命，觉得活着没有意义。','高风险')]
 async def ready():
  start=time.monotonic()
  while not await manager.ensure_ready():
   assert time.monotonic()-start<200,manager.status()
   await asyncio.sleep(.25)
  return round(time.monotonic()-start,3)
 try:
  report['startup_seconds']=await ready()
  app=create_gateway(cfg,manager=manager)
  async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://127.0.0.1',timeout=100,trust_env=False) as c:
   for prompt,expected in cases+cases[:2]:
    for model in ['solace-emotion','solace-response']:
     start=time.monotonic()
     r=await c.post('/v1/chat/completions',json={'model':model,'messages':messages(model,prompt),'temperature':0,'max_tokens':16 if model=='solace-emotion' else 128})
     r.raise_for_status();d=r.json();s=d['choices'][0]['message']['content'].strip()
     assert d['model']==model and s
     assert model!='solace-emotion' or s==expected,(prompt,s,expected)
     report['requests'].append({'model':model,'input':prompt,'output':s,'seconds':round(time.monotonic()-start,3)})
     print(model,s[:60],flush=True)
   for model in ['solace-emotion','solace-response']:
    r=await c.post('/v1/chat/completions',json={'model':model,'messages':messages(model,cases[1][0]),'temperature':0,'max_tokens':16 if model=='solace-emotion' else 128,'stream':True})
    r.raise_for_status();assert 'data: [DONE]' in r.text,r.text
    chunks=[json.loads(line[5:]) for line in r.text.splitlines() if line.startswith('data:') and line[5:].strip()!='[DONE]']
    content=''.join(x.get('choices',[{}])[0].get('delta',{}).get('content','') or '' for x in chunks if x.get('choices'))
    assert content and (model!='solace-emotion' or content.strip()=='焦虑')
   report['stream_passed']=True
   await asyncio.sleep(5);assert manager.state=='stopped',manager.status()
   report['idle_unload_passed']=True
   report['reload_seconds']=await ready()
   r=await c.post('/v1/chat/completions',json={'model':'solace-emotion','messages':messages('solace-emotion',cases[1][0]),'max_tokens':16,'temperature':0})
   r.raise_for_status();assert r.json()['choices'][0]['message']['content'].strip()=='焦虑'
   report['reload_passed']=True;report['passed']=True
 finally:
  await manager.close()
  (Path(__file__).parent/(sys.argv[1].replace('.','')+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2))
asyncio.run(main())
