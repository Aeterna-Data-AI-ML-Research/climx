import fsspec, h5py, time
u='https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/full/NorESM2-MM_r1i1p1f1_with_forcing_train_ssp126.nc'
t=time.time()
f=fsspec.filesystem('http').open(u,'rb',block_size=2**20,cache_type='blockcache')
h=h5py.File(f,'r'); print('open',time.time()-t,flush=True)
for v in ['tas','pr']:
    d=h[v]; print(v, d.chunks, d.compression, d.shuffle, d.fletcher32, d.dtype, flush=True)
    offs=[]
    d.id.chunk_iter(lambda si: offs.append((si.byte_offset, si.size, si.chunk_offset)))
    print(v, len(offs), offs[:2], offs[-1], 'span GB', (offs[-1][0]-offs[0][0])/1e9, 'sum GB', sum(o[1] for o in offs)/1e9, time.time()-t, flush=True)
    srt=sorted(offs); gaps=sum(1 for a,b in zip(srt,srt[1:]) if b[0]!=a[0]+a[1]); print('noncontiguous gaps', gaps, flush=True)
