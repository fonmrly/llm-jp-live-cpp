# SPDX-License-Identifier: Apache-2.0
"""Fetch the four pinned components without duplicating HF caches."""
import concurrent.futures, hashlib, json, pathlib, subprocess, sys

root = pathlib.Path(sys.argv[1])
live = ('llm-jp/llm-jp-live-v1', '1999173fbc64b0f017854d107ec3a9cf4c08bf2a')
curl = ['curl', '--fail', '--silent', '--show-error', '--location', '--retry', '5']
def fetch(job):
    repo, revision, folder, f = job
    name = f['rfilename']
    if pathlib.Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Expected a single filename")
    path = root / folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + '.part')
    if not path.exists():
        print('fetch',path,flush=True)
        if not part.exists() or part.stat().st_size < f['size']:
            subprocess.run(curl + ['-C','-', '-o',str(part),f'https://huggingface.co/{repo}/resolve/{revision}/{name}'],check=True)
    src = path if path.exists() else part
    if src.stat().st_size != f['size']:
        raise ValueError(src)
    with src.open('rb') as fp:
        if 'lfs' in f:
            ok = hashlib.file_digest(fp, 'sha256').hexdigest() == f['lfs']['sha256']
        else:
            ok = hashlib.sha1(f"blob {f['size']}\0".encode()+fp.read()).hexdigest() == f['blobId']
    if not ok:
        raise ValueError(f'checksum {src}')
    if src == part:
        part.rename(path)
    print('verified',path,flush=True)

def files(folder, spec):
    repo, revision = spec
    url = f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true'
    j = json.loads(subprocess.check_output(curl+[url]))
    if j["sha"] != revision:
        raise ValueError(f"Unexpected revision for {repo}")
    return {f['rfilename']:(repo, revision, folder, f) for f in j['siblings']}

if __name__ == '__main__':
    top = files('',live)
    fetch(top['config.json'])
    raw = (root / "config.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "d50676be1a7c77df2e9b487f4eacfc95fda99dd23482dd1419d857872bad1934":
        raise ValueError("Unexpected model configuration")
    cfg = json.loads(raw)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        jobs = [pool.submit(fetch,top[n]) for n in ('model.safetensors','LICENSE','NOTICE')]
        for key in ['mimi','encoder','llm']:
            c = cfg[key]
            ff = files(key,(c['repo'],c['revision']))
            names = {'mimi':[cfg['mimi']['file']], 'encoder':['config.json','preprocessor_config.json','model.safetensors'],
                     'llm':[n for n in ff if '/' not in n and n.endswith(('.json','.safetensors','.jinja'))]}[key]
            jobs += [pool.submit(fetch,ff[n]) for n in names]
        for job in jobs:
            job.result()
