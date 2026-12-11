import fsspec, h5py, time, sys
u='https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/main/full/NorESM2-MM_r1i1p1f1_with_forcing_train_ssp126.nc'
t=time.time()
fs=fsspec.filesystem('http')
f=fs.open(u,'rb',block_size=8*2**20,cache_type='readahead')
h=h5py.File(f,'r'); print('open',time.time()-t,flush=True)
d=h['tas']; print(d.shape,d.chunks,d.compression,time.time()-t,flush=True)
x=d[0,0:365]; print('read 365 days',x.shape,time.time()-t,flush=True)
