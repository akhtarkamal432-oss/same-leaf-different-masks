"""Count operations on CPU; measure GPU timing in one fresh process per model."""
from __future__ import annotations
import argparse
import gc
import math
import time
from collections import Counter
from contextlib import nullcontext
from importlib.metadata import version
import numpy as np
import pandas as pd
import torch
from PIL import Image
from bootstrap import PROJECT
from stage_common import *

MAC_OPERATORS={'conv','linear','matmul','bmm','mm','addmm','einsum','attention_matmul'}

def attention_macs(inputs,outputs):
    from fvcore.nn.jit_handles import get_shape
    q,k,v=[get_shape(t) for t in inputs[:3]]
    if any(x is None for x in [q,k,v]) or q[:-2]!=k[:-2] or k[:-2]!=v[:-2]:
        raise ValueError('Attention shape unsupported; grouped/broadcast attention must be audited.')
    return Counter(attention_matmul=math.prod(q[:-2])*q[-2]*k[-2]*(q[-1]+v[-1]))

def operation_counts(model,size):
    """FMA=2 adds only another MAC contribution, never doubles all scalar ops."""
    from fvcore.nn import FlopCountAnalysis
    model=model.cpu().eval()
    x=torch.zeros(1,3,size,size)
    with torch.no_grad():
        analysis=FlopCountAnalysis(model,(x,)).set_op_handle('aten::scaled_dot_product_attention',attention_macs)
        analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False).tracer_warnings('none')
        total=float(analysis.total());by_op=dict(analysis.by_operator())
    macs=float(sum(v for k,v in by_op.items() if k in MAC_OPERATORS))
    unsupported=dict(analysis.unsupported_ops())
    return dict(input_size=size,batch_size=1,traced_gflops_fma1=total/1e9,
        traced_gflops_fma2=(total+macs)/1e9,gmacs_linear_algebra=macs/1e9,
        other_counted_gops=(total-macs)/1e9,by_operator_fma1=by_op,unsupported_ops=unsupported,
        count_status='partial_operator_coverage' if unsupported else 'supported_trace_estimate',
        profiler='fvcore '+version('fvcore'),
        notes='Conv/linear/matmul/einsum MAC=one multiply-accumulate. FMA1 uses fvcore defaults; FMA2 adds one operation per counted MAC. Normalization/interpolation scalar counts are not doubled. Softmax, activations and scalar ops may be ignored or unsupported; inspect the operator report. Includes the model wrapper output resize; excludes argmax and severity reduction.')

def amp(precision):
    return nullcontext() if precision=='fp32' else torch.autocast('cuda',dtype=torch.bfloat16)

@torch.inference_mode()
def gpu_measure(model,size,batch,precision,warmup=30,repeats=100,trials=3):
    x=torch.randn(batch,3,size,size,device='cuda')
    def forward():
        with amp(precision): return model(x)
    raw=[];windows=[];memory=[]
    for trial in range(trials):
        for _ in range(warmup):
            y=forward(); del y
        torch.cuda.synchronize();torch.cuda.empty_cache()
        baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        # Isolated requests: synchronize each request and also record host wall time.
        for i in range(repeats):
            torch.cuda.synchronize();t=time.perf_counter()
            start.record();y=forward();end.record();end.synchronize()
            wall_ms=(time.perf_counter()-t)*1000
            raw.append(dict(trial=trial,request=i,gpu_ms=start.elapsed_time(end),wall_ms=wall_ms))
            del y
        # Throughput is measured over an actual continuous window, without per-batch synchronization.
        torch.cuda.synchronize();t=time.perf_counter();start.record()
        for _ in range(repeats):
            y=forward();del y
        end.record();end.synchronize();wall=time.perf_counter()-t
        windows.append(dict(trial=trial,n_images=batch*repeats,gpu_ms=start.elapsed_time(end),
                            wall_seconds=wall,images_per_second=batch*repeats/wall))
        memory.append(dict(trial=trial,baseline_allocated_mib=baseline/2**20,
            peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
            incremental_peak_allocated_mib=(torch.cuda.max_memory_allocated()-baseline)/2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20))
    gpu=np.array([r['gpu_ms'] for r in raw]);wall=np.array([r['wall_ms'] for r in raw])
    result=dict(batch_size=batch,precision=precision,input_size=size,
        gpu_median_batch_ms=float(np.median(gpu)),gpu_p95_batch_ms=float(np.quantile(gpu,.95)),
        wall_median_batch_ms=float(np.median(wall)),wall_p95_batch_ms=float(np.quantile(wall,.95)),
        sustained_images_per_second_mean=float(np.mean([r['images_per_second'] for r in windows])),
        sustained_images_per_second_sd=float(np.std([r['images_per_second'] for r in windows],ddof=1)) if trials>1 else None,
        peak_allocated_mib=max(r['peak_allocated_mib'] for r in memory),
        incremental_peak_allocated_mib=max(r['incremental_peak_allocated_mib'] for r in memory),
        peak_reserved_mib=max(r['peak_reserved_mib'] for r in memory),
        raw_requests=raw,throughput_windows=windows,memory_trials=memory)
    del x;torch.cuda.empty_cache()
    return result

def pipeline_sample(manifest,n_each=4):
    """Fixed IDs per disease and deterministic order; selected without error scores."""
    return manifest.sort_values('sample_id').groupby(['dataset','disease'],group_keys=False).head(n_each)

@torch.inference_mode()
def pipeline_measure(model,manifest,size,precision,regression,trials=3):
    from akseverity.data import letterbox,tensor_image
    from akseverity.evaluation import original_logits
    from akseverity.common import resolve_path
    chosen=pipeline_sample(manifest)
    decoded=[(r.sample_id,Image.open(resolve_path(r.image)).convert('RGB')) for r in chosen.itertuples()]
    def infer(image):
        original_shape=(image.height,image.width)
        resized,_,box=letterbox(image,None,size)
        x=tensor_image(resized).unsqueeze(0).to('cuda')
        with amp(precision): output=model(x)[0]
        if regression: return float(output.float().cpu())*100
        restored=original_logits(output,dict(box=box,original_shape=original_shape))
        pred=restored.argmax(0);leaf=(pred>0).sum();lesion=(pred==2).sum()
        severity=torch.where(leaf>0,100.*lesion/leaf,torch.tensor(float('nan'),device=leaf.device))
        return float(severity.cpu())
    for _,im in decoded:infer(im)
    records=[]
    for trial in range(trials):
        for sid,im in decoded:
            torch.cuda.synchronize();t=time.perf_counter();severity=infer(im);torch.cuda.synchronize()
            records.append(dict(trial=trial,sample_id=sid,native_width=im.width,native_height=im.height,
                                wall_ms=(time.perf_counter()-t)*1000,pred_severity=severity))
    ms=np.array([r['wall_ms'] for r in records])
    return dict(precision=precision,input_size=size,n_unique_images=len(decoded),
        median_ms=float(np.median(ms)),p95_ms=float(np.quantile(ms,.95)),raw_requests=records,
        scope='Decoded RGB PIL image -> letterbox/normalization -> CPU-to-GPU transfer -> forward -> native logits restoration -> argmax -> CPU severity scalar. Batch 1. Excludes disk decode, model loading, GT access, overlay rendering and file output.')

def nvidia_snapshot():
    try:
        result=subprocess.run(['nvidia-smi','--query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm','--format=csv'],capture_output=True,text=True,timeout=10)
        return result.stdout.strip() if result.returncode==0 else result.stderr.strip()
    except (OSError,subprocess.TimeoutExpired) as e:return str(e)

def worker(a):
    from akseverity.data import read_manifest
    from akseverity.common import provenance,seed_everything
    if not torch.cuda.is_available():raise RuntimeError('GPU efficiency measurement requires CUDA; CPU timings are not substituted.')
    if a.device!='cuda' and a.device!='cuda:0':raise ValueError('Use CUDA_VISIBLE_DEVICES to select one GPU; --device must be cuda or cuda:0.')
    torch.set_num_threads(1);seed_everything(42,True)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    if 'bf16' in a.precisions and not torch.cuda.is_bf16_supported():raise RuntimeError('Requested BF16 is unsupported.')
    run=run_path(a.baseline,'pds',a.model,0,42)
    c,checkpoint_hash=verified_checkpoint(run,digest(a.manifest))
    spec=dict(model=a.model,checkpoint_sha256=checkpoint_hash,manifest_sha256=digest(a.manifest),
        input_size=c['config']['image_size'],count_sizes=a.count_sizes,precisions=a.precisions,
        batches=[1,a.throughput_batch],warmup=a.warmup,repeats=a.repeats,trials=a.trials,
        extension_sha256=extension_hash(),gpu_name=torch.cuda.get_device_name(0),
        gpu_capability=list(torch.cuda.get_device_capability(0)),gpu_total_memory=torch.cuda.get_device_properties(0).total_memory,
        torch_version=str(torch.__version__),cuda_version=torch.version.cuda,cudnn_version=torch.backends.cudnn.version())
    a.out.mkdir(parents=True,exist_ok=True);guard(a.out/'protocol.json',spec)
    if (a.out/'result.json').exists():
        print(f'Efficiency already complete: {a.model}',flush=True);return
    m=model_from_checkpoint(c,torch.device('cpu'))
    parameter_count=sum(p.numel() for p in m.parameters())
    parameter_bytes=sum(p.numel()*p.element_size() for p in m.parameters())
    buffer_bytes=sum(p.numel()*p.element_size() for p in m.buffers())
    counts=[operation_counts(m,size) for size in a.count_sizes]
    # Training checkpoints include optimizer state: never label their file size as deployment weights.
    del c;gc.collect()
    environment=provenance();before=nvidia_snapshot()
    m=m.cuda().eval(); manifest=read_manifest(a.manifest)
    timing=[];pipeline=[]
    for precision in a.precisions:
        for batch in dict.fromkeys([1,a.throughput_batch]):
            try:
                result=gpu_measure(m,spec['input_size'],batch,precision,a.warmup,a.repeats,a.trials)
                result['status']='ok';timing.append(result)
            except torch.cuda.OutOfMemoryError:
                gc.collect();torch.cuda.empty_cache()
                timing.append(dict(batch_size=batch,precision=precision,input_size=spec['input_size'],status='out_of_memory'))
        pipeline.append(pipeline_measure(m,manifest,spec['input_size'],precision,a.model=='regressor_r34',a.trials))
    write_json(a.out/'result.json',dict(protocol=spec,parameters=parameter_count,parameters_m=parameter_count/1e6,
        trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad),
        fp32_parameter_mib=parameter_bytes/2**20,buffer_mib=buffer_bytes/2**20,
        checkpoint_file_mib=(run/'best.pt').stat().st_size/2**20,counts=counts,timing=timing,pipeline=pipeline,
        environment=environment,nvidia_smi_before=before,nvidia_smi_after=nvidia_snapshot(),
        backend=dict(tf32=False,cudnn_benchmark=False,deterministic_warn_only=True,torch_compile=False,cpu_threads=1,
            memory_format='contiguous NCHW',weights='FP32 with per-call BF16 autocast or FP32',
            scope='Model-only forward timings include wrapper resize and dtype conversion; input is resident on GPU. Separate pipeline latency includes preprocessing and severity output.')))
    print(f'Efficiency complete: {a.model}',flush=True)

def run_efficiency(base,manifest_path,out,device='cuda',count_sizes=(640,512),precisions=('fp32','bf16'),
                   throughput_batch=4,warmup=30,repeats=100,trials=3):
    for model in MODELS:
        command([sys.executable,Path(__file__),'--baseline',base,'--manifest',manifest_path,'--model',model,
            '--out',out/model,'--device',device,'--count-sizes',*count_sizes,'--precisions',*precisions,
            '--throughput-batch',throughput_batch,'--warmup',warmup,'--repeats',repeats,'--trials',trials])
    counts=[];timing=[];pipeline=[]
    for model in MODELS:
        r=read_json(out/model/'result.json')
        common=dict(model=model,parameters_m=r['parameters_m'],fp32_parameter_mib=r['fp32_parameter_mib'])
        for c in r['counts']:
            counts.append(dict(**common,**{k:v for k,v in c.items() if not isinstance(v,dict)},
                unsupported_ops_json=json.dumps(c['unsupported_ops'],sort_keys=True)))
        for t in r['timing']:
            timing.append(dict(**common,**{k:v for k,v in t.items() if not isinstance(v,(dict,list))}))
        for p in r['pipeline']:
            pipeline.append(dict(model=model,**{k:v for k,v in p.items() if not isinstance(v,(dict,list))}))
    pd.DataFrame(counts).to_csv(out/'complexity.csv',index=False)
    pd.DataFrame(timing).to_csv(out/'gpu_timing.csv',index=False)
    pd.DataFrame(pipeline).to_csv(out/'pipeline_timing.csv',index=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cuda');p.add_argument('--count-sizes',nargs='+',type=int,default=[640,512])
    p.add_argument('--precisions',nargs='+',choices=['fp32','bf16'],default=['fp32','bf16'])
    p.add_argument('--throughput-batch',type=int,default=4);p.add_argument('--warmup',type=int,default=30)
    p.add_argument('--repeats',type=int,default=100);p.add_argument('--trials',type=int,default=3)
    a=p.parse_args()
    if min(a.throughput_batch,a.warmup,a.repeats,a.trials)<1 or any(s<64 or s%32 for s in a.count_sizes):
        p.error('Positive counts and sizes that are multiples of 32 (at least 64) are required.')
    worker(a)
