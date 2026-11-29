"""Fill the raw RGB cache in first-training-use order; no feature extraction."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fpp.datasets import rgb_path
from fpp.sampling import DrawSampler


def main(a):
    path=a.data_root/'manifest.json'
    while not path.exists(): time.sleep(2)
    m=json.loads(path.read_text());episodes=[e for e in m['episodes'] if e['split']=='train']
    seen=set();ordered=[]
    for batch in DrawSampler(len(episodes),2000,8,42):
        for index,_ in batch:
            if index not in seen: seen.add(index);ordered.append(episodes[index])
        if len(seen)==len(episodes): break
    def fetch(ep):
        rgb_path(ep,m.get('proxy'),a.data_root)
        return ep['rgb_bytes']
    complete=0;total=0
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for future in as_completed([pool.submit(fetch,ep) for ep in ordered]):
            total+=future.result();complete+=1
            if complete%10==0 or complete==len(episodes):
                print(json.dumps(dict(cached_episodes=complete,total_episodes=len(episodes),rgb_gb=total/1e9)),flush=True)
    (a.data_root/'rgb-cache-complete.json').write_text(json.dumps(dict(episodes=complete,bytes=total)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--workers',type=int,default=4);main(p.parse_args())
