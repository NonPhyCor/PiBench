import os
import json
import shutil
import hashlib
import argparse
import subprocess
import requests

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLLAMA="http://127.0.0.1:11434"


def sha256_of(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def ollama_tags():
    r=requests.get(OLLAMA+"/api/tags",timeout=10)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models",[])]


def pull_tflite(entry,base_url):
    path=entry["model"]
    want=entry.get("sha256","")

    if os.path.exists(path):
        if not want or sha256_of(path)==want:
            return "cached"
        print("  checksum mismatch, downloading again")

    url=entry.get("url")
    if not url:
        if not base_url:
            return "FAILED: no url for this model and release_base_url is empty in the manifest"
        url=base_url.rstrip("/")+"/"+os.path.basename(path)

    os.makedirs(os.path.dirname(path),exist_ok=True)
    tmp=path+".part"

    try:
        with requests.get(url,stream=True,timeout=60) as r:
            r.raise_for_status()
            with open(tmp,"wb") as f:
                for chunk in r.iter_content(1024*1024):
                    f.write(chunk)
    except Exception as e:
        if os.path.exists(tmp):
            os.remove(tmp)
        return "FAILED: "+str(e)

    got=sha256_of(tmp)
    if want and got!=want:
        os.remove(tmp)
        return "FAILED: checksum mismatch, expected "+want[:12]+" got "+got[:12]

    os.replace(tmp,path)
    if not want:
        return "downloaded (no sha256 in manifest, file hash is "+got+")"
    return "downloaded"


def pull_ollama(entry):
    tag=entry["model"]

    if tag in ollama_tags():
        return "cached"

    res=subprocess.run(["ollama","pull",tag])
    if res.returncode!=0:
        return "FAILED: ollama pull exited with code "+str(res.returncode)
    if tag not in ollama_tags():
        return "FAILED: tag not listed after pull"
    return "downloaded"


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",default="models/manifest.json")
    parser.add_argument("--group",default=None)
    parser.add_argument("--skip-tflite",action="store_true")
    parser.add_argument("--skip-ollama",action="store_true")
    args=parser.parse_args()

    os.chdir(ROOT)
    with open(args.manifest) as f:
        manifest=json.load(f)

    entries=manifest["models"]
    if args.group:
        entries=[e for e in entries if e.get("group")==args.group]

    free=shutil.disk_usage(".").free/(1024**3)
    print("free disk space: "+str(round(free,1))+" GB")

    ollama_error=None
    if not args.skip_ollama and any(e["backend"]=="ollama" for e in entries):
        if shutil.which("ollama") is None:
            ollama_error="ollama is not installed (https://ollama.com/download)"
        else:
            try:
                ollama_tags()
            except Exception as e:
                ollama_error="Ollama server not reachable: "+str(e)

    results=[]
    for i,entry in enumerate(entries):
        name=entry["model_name"]
        print("["+str(i+1)+"/"+str(len(entries))+"] "+name)

        if entry["backend"]=="tflite":
            if args.skip_tflite:
                continue
            res=pull_tflite(entry,manifest.get("release_base_url",""))
        else:
            if args.skip_ollama:
                continue
            if ollama_error:
                res="FAILED: "+ollama_error
            else:
                res=pull_ollama(entry)

        print("  "+res)
        results.append((name,res))

    failed=[r for r in results if r[1].startswith("FAILED")]
    print("")
    print(str(len(results)-len(failed))+" ok, "+str(len(failed))+" failed")
    for name,res in failed:
        print("  "+name+": "+res)
    print("Next: python3 scripts/check_models.py")

    raise SystemExit(1 if failed else 0)
