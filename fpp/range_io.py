"""Verified HTTP ranges for immutable HDF5 metadata and raw RGB byte caches."""
import io
import os
from pathlib import Path
import re
import subprocess
import shutil
import uuid

from filelock import FileLock


def fetch_range(url, first, size, destination, total, proxy=None, *, interface=None, direct=False):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(destination)+'.lock', timeout=1800):
        if destination.exists() and destination.stat().st_size == size:
            return destination
        temporary = destination.with_name(destination.name+f'.{uuid.uuid4().hex}.partial')
        headers = temporary.with_suffix('.headers')
        curl=shutil.which('curl.exe' if os.name=='nt' else 'curl')
        if curl is None: raise RuntimeError('Install curl to fetch missing raw RGB')
        cmd = [curl,'-sS','-L','--fail','--retry','8','--retry-all-errors','--retry-delay','2',
               '--connect-timeout','30','--max-time','900','-D',str(headers),
               '-H',f'Range: bytes={first}-{first+size-1}']
        if interface or direct:
            if proxy:
                raise ValueError('Select a direct interface or a proxy')
            cmd += ['-4', '--noproxy', '*', '--proxy', '', '--max-filesize', str(size)]
            if interface:
                cmd += ['--interface', interface]
        elif proxy:
            cmd += ['--proxy',proxy]
        cmd += [url+f'&range={first}-{first+size-1}', '-o',str(temporary)]
        try:
            subprocess.run(cmd,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            entries = re.findall(r'content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)',headers.read_text(),re.I)
            expected=(str(first),str(first+size-1),str(total))
            if not entries or entries[-1] != expected or temporary.stat().st_size != size:
                raise ValueError(f'Invalid HTTP range response: {destination}')
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True); headers.unlink(missing_ok=True)
    return destination


class RemoteHDF5(io.RawIOBase):
    def __init__(self, url, size, cache, proxy=None, block=65536, *, interface=None, direct=False):
        self.url,self.size,self.cache,self.proxy,self.block=url,size,Path(cache),proxy,block
        self.interface=interface
        self.direct=direct
        self.position=0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        return self.position
    def read(self,size=-1):
        stop=self.size if size<0 else min(self.position+size,self.size)
        output=[]
        while self.position<stop:
            first=self.position//self.block*self.block
            count=min(self.block,self.size-first)
            path=fetch_range(self.url,first,count,self.cache/str(first),self.size,self.proxy,
                             interface=self.interface,direct=self.direct)
            data=path.read_bytes(); take=min(stop,first+count)-self.position
            output.append(data[self.position-first:self.position-first+take]);self.position+=take
        return b''.join(output)
    def readinto(self,buffer):
        data=self.read(len(buffer));buffer[:len(data)]=data;return len(data)
