"""Only generate the final-step supplement; preserve all original comparisons."""
import asyncio,json,time,os
from pathlib import Path
from dataclasses import replace
import httpx
from experiments.qwen3_bonus.common import ROOT,sha256,read_jsonl,write_json
from experiments.qwen3_bonus.serving import ServingConfig,EngineManager,port_is_free
from experiments.qwen3_bonus.gdpo_evaluation import checkpoint_digest

async def main():
 root=ROOT/'artifacts/perm-grpo-20261024';out=root/'supplement-step64';old=root/'evaluation-final'
 cfg=replace(ServingConfig.from_file(ROOT/'configs/serving.local.json'),response_adapter=str(ROOT/'artifacts/adapters/solace-response-perm-grpo64'),engine_port=18184,gateway_port=18183,idle_seconds=1800)
 if not port_is_free(18182):raise RuntimeError('Local deployed engine still loaded; preserve its ownership and stop before supplement')
 cases=read_jsonl(root/'data/response_test.jsonl');prior=json.loads((old/'test/provenance.json').read_text())
 assert sha256(root/'data/response_test.jsonl')==prior['data_sha256'] and len(cases)==80
 weights=Path(cfg.response_adapter)/'adapter_model.safetensors';expected=root/'runtime-18303-final/run/adapter_snapshots/step-000064/adapter_model.safetensors'
 assert sha256(weights)==sha256(expected)
 assert checkpoint_digest(Path(cfg.model_path))==prior['converted_base_sha256']
 provenance={'step':64,'case_count':80,'source_snapshot_sha256':sha256(expected),'adapter_config_sha256':sha256(Path(cfg.response_adapter)/'adapter_config.json'),'old_provenance_sha256':sha256(old/'test/provenance.json'),'data_sha256':prior['data_sha256'],'base_revision':prior['base_revision'],'converted_base_sha256':prior['converted_base_sha256'],'chat_template_sha256':prior['chat_template_sha256'],'temperature':0,'max_tokens':256,'quantization':'4bit','old_captures_reused':True,'paid_api_calls':0}
 assert not (out/'captures.jsonl').exists();write_json(out/'provenance.json',provenance)
 manager=EngineManager(cfg);start=time.monotonic()
 try:
  deadline=time.monotonic()+180
  while not await manager.ensure_ready():
   if manager.state=='failed' or time.monotonic()>deadline:raise RuntimeError('Supplement engine unavailable')
  async with httpx.AsyncClient(timeout=90,trust_env=False,follow_redirects=False) as client:
   with (out/'captures.jsonl').open('x',encoding='utf-8',buffering=1) as stream:
    for i,case in enumerate(cases):
     begin=time.monotonic();r=await client.post(cfg.engine_url+'/v1/chat/completions',headers=manager.headers,json={'model':'solace-response','messages':case['prompt'],'temperature':0,'max_tokens':256,'stream':False});r.raise_for_status();body=r.json();assert body['model']=='solace-response'
     choice=body['choices'][0]
     record={'id':case['id'],'variant':'perm64','prompt':case['prompt'],'response':choice['message']['content'],'adapter_sha256':sha256(weights),'base_revision':prior['base_revision'],'converted_base_sha256':prior['converted_base_sha256'],'chat_template_sha256':prior['chat_template_sha256'],'temperature':0,'max_tokens':256,'quantization':'4bit','finish_reason':choice.get('finish_reason'),'usage':body.get('usage'),'elapsed_seconds':time.monotonic()-begin}
     stream.write(json.dumps(record,ensure_ascii=False)+'\n');stream.flush();os.fsync(stream.fileno())
     write_json(out/'progress.json',{'captured':i+1,'expected':80,'elapsed_seconds':time.monotonic()-start});print(f'Final step: {i+1}/80',flush=True)
  assert len(read_jsonl(out/'captures.jsonl'))==80
  write_json(out/'complete.json',{'count':80,'genuine_inference':True,'captures_sha256':sha256(out/'captures.jsonl'),'elapsed_seconds':time.monotonic()-start})
 finally:await manager.close()

asyncio.run(main())
