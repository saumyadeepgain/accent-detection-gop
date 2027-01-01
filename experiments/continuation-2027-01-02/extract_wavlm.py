"""Frozen, pinned WavLM feature extraction, CPU only; private output."""
import argparse,json,hashlib,io
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly
import torch
from transformers import WavLMModel
from extract_local import plan, EXPECTED_SHA

PIN="3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51"
RATE=16000
WINDOW=40000
LAYERS=(6,9)

@torch.inference_mode()
def extract(model,wave,sr):
    x=resample_poly(wave.mean(1),RATE,sr)
    if len(x)<WINDOW or not np.isfinite(x).all():raise ValueError("invalid waveform")
    positions=np.asarray([.25,.75])*(len(x)-WINDOW)
    crops=np.stack([x[int(i):int(i)+WINDOW] for i in positions]).astype(np.float32)
    st=crops.std(1,keepdims=True)
    if st.min()<1e-5:raise ValueError("empty sampled window")
    tensor=torch.from_numpy((crops-crops.mean(1,keepdims=True))/st)
    hidden=model(tensor,output_hidden_states=True).hidden_states
    result={}
    for i in LAYERS:
        bank=hidden[i].flatten(0,1)
        vec=torch.cat((bank.mean(0),bank.std(0,correction=0))).cpu().numpy()
        if not np.isfinite(vec).all():raise ValueError("nonfinite encoder output")
        result[f"wavlm{i}"]=vec
    return result

def run(source,out,threads=2):
    source=Path(source);out=Path(out)
    weight=source/"wavlm/pytorch_model.bin"
    with weight.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=PIN:raise ValueError("encoder digest mismatch")
    files=[source/f"archive{i}.parquet" for i in range(3)]
    for i,p in enumerate(files):
        with p.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=EXPECTED_SHA[i]:raise ValueError("shard digest mismatch")
    names=[]
    for p in files:names+=pq.ParquetFile(p).read(columns=["audio.path"],use_threads=False)["audio"].combine_chunks().field("path").to_pylist()
    lookup,_=plan(names);total=len(lookup)
    torch.set_num_threads(threads);torch.set_num_interop_threads(1);torch.manual_seed(42)
    model=WavLMModel.from_pretrained(source/"wavlm",local_files_only=True).eval()
    model.encoder.layers=torch.nn.ModuleList(list(model.encoder.layers[:max(LAYERS)]))
    rows=[];digests=set()
    for p in files:
        for batch in pq.ParquetFile(p).iter_batches(16,columns=["audio"],use_threads=False):
            for item in batch.column(0):
                name=item["path"].as_py()
                if name not in lookup:continue
                wave,sr=sf.read(io.BytesIO(item["bytes"].as_py()),dtype="float32",always_2d=True)
                digest=hashlib.sha256(wave.tobytes()).digest()
                if digest in digests:raise ValueError("duplicate decoded waveform")
                digests.add(digest)
                y,part,rank=lookup.pop(name)
                rows.append(dict(y=y,split=part,rank=rank,**extract(model,wave,sr)))
                if len(rows)%10==0:print(f"WavLM {len(rows)}/{total}",flush=True)
    if lookup:raise ValueError("missing planned entries")
    rows.sort(key=lambda r:(r["y"],r["rank"]))
    np.savez_compressed(out,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source");p.add_argument("out");p.add_argument("--threads",type=int,default=2);a=p.parse_args();run(a.source,a.out,a.threads)
