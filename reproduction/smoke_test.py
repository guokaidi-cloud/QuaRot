"""GPU kernels and a tiny random LLaMA: functional validation, not paper accuracy."""
import sys,math,json
from pathlib import Path
from types import SimpleNamespace
import torch
import transformers
import fast_hadamard_transform
import quarot
from quarot.functional import pack_i4
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'fake_quant'))
import rotation_utils,quant_utils,gptq_utils,hadamard_utils,model_utils,eval_utils

def main():
 torch.manual_seed(0)
 result={'torch':torch.__version__,'torch_cuda':torch.version.cuda,'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(0)}
 x=torch.randn(8,128,device='cuda',dtype=torch.float32)
 h=fast_hadamard_transform.hadamard_transform
 restored=h(h(x,scale=1/math.sqrt(128)),scale=1/math.sqrt(128))
 result['hadamard_roundtrip_max_error']=(x-restored).abs().max().item()
 torch.testing.assert_close(restored,x,rtol=1e-5,atol=1e-5)
 a=torch.randint(-8,8,(32,128),device='cuda',dtype=torch.int32)
 b=torch.randint(-8,8,(32,128),device='cuda',dtype=torch.int32)
 actual=quarot.matmul(pack_i4(a),pack_i4(b))
 expected=(a.float()@b.float().T).to(torch.int32)
 torch.testing.assert_close(actual,expected,rtol=0,atol=0)
 result['int4_gemm_exact_match']=True
 config=transformers.LlamaConfig(vocab_size=128,hidden_size=128,intermediate_size=256,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=4,max_position_embeddings=64,attn_implementation='eager')
 model=transformers.LlamaForCausalLM(config).half().eval().cuda();model.seqlen=32
 tokens=torch.randint(0,128,(1,32),device='cuda')
 with torch.no_grad():baseline=model(tokens).logits.float().cpu()
 model.cpu()
 args=SimpleNamespace(rotate_mode='hadamard',nsamples=4,w_bits=4,w_asym=False,w_clip=True,w_groupsize=-1,int8_down_proj=False,percdamp=.01,act_order=False)
 rotation_utils.fuse_layer_norms(model)
 # Upstream preprocessing centers embeddings and replaces normalization.
 # Compare the rotation itself against this prepared model.
 with torch.no_grad():baseline=model.cuda()(tokens).logits.float().cpu()
 model.cpu()
 rotation_utils.rotate_model(model,args)
 quant_utils.add_actquant(model)
 layers=quant_utils.find_qlayers(model)
 for name,layer in layers.items():
  if 'down_proj' in name:
   had_K,K=hadamard_utils.get_hadK(config.intermediate_size)
   layer.online_full_had=True;layer.had_K=had_K;layer.K=K;layer.fp32_had=True
  if 'o_proj' in name:
   had_K,K=hadamard_utils.get_hadK(config.num_attention_heads)
   layer.online_partial_had=True;layer.had_K=had_K;layer.K=K;layer.had_dim=32;layer.fp32_had=True
 with torch.no_grad():rotated=model.cuda()(tokens).logits.float().cpu()
 result['tiny_llama_rotation_max_error']=(baseline-rotated).abs().max().item()
 torch.testing.assert_close(rotated,baseline,rtol=.03,atol=.004)
 model.cpu()
 loader=[(torch.randint(0,128,(1,32)),None) for _ in range(4)]
 q=gptq_utils.gptq_fwrd(model,loader,torch.device('cuda'),args)
 result['gptq_quantized_linear_layers']=len(q)
 for name,layer in quant_utils.find_qlayers(model,layers=[quant_utils.ActQuantWrapper]).items():
  layer.quantizer.configure(bits=16 if 'lm_head' in name else 4,groupsize=-1,sym=True,clip_ratio=.9)
  if 'v_proj' in name:layer.out_quantizer.configure(bits=4,groupsize=32,sym=False,clip_ratio=.95)
 for layer in model.model.layers:
  rotation_utils.add_qk_rotation_wrapper_after_function_call_in_forward(layer.self_attn,model_utils.get_rope_function_name(model),config=config,k_bits=4,k_groupsize=32,k_sym=False,k_clip_ratio=.95)
 with torch.no_grad():output=model.cuda()(tokens).logits.float().cpu()
 assert torch.isfinite(output).all()
 result['tiny_llama_w4a4kv4_finite']=True
 result['tiny_llama_w4a4kv4_logits_mse']=(output-baseline).square().mean().item()
 eval_args=SimpleNamespace(model='meta-llama/Llama-2-7b-hf',bsz=1,capture_layer_io=False,layer_idx=0,eval_dataset='synthetic')
 ppl=eval_utils.evaluator(model,SimpleNamespace(input_ids=tokens.cpu()),torch.device('cuda'),eval_args)
 assert math.isfinite(ppl) and ppl>0
 result['tiny_llama_synthetic_ppl']=ppl
 result['note']='Random tiny model and synthetic tokens. Rotation compared after upstream embedding-centering/norm preprocessing. This is not pretrained LLaMA-2 perplexity.'
 (ROOT/'reproduction/logs/smoke-result.json').write_text(json.dumps(result,indent=2))
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
