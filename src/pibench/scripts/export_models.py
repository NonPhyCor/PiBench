import os
os.environ["TF_USE_LEGACY_KERAS"]="1"
os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"

import json
import shutil
import hashlib
import inspect
import argparse
import numpy as np
import tensorflow as tf

ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KERAS_APPS={
    "convnext_tiny":"ConvNeXtTiny",
    "efficientnet_v2_b0":"EfficientNetV2B0",
    "efficientnet_v2_s":"EfficientNetV2S",
    "mobilenet_v3_large":"MobileNetV3Large",
}
HF_ENCODERS={
    "bge_small_en_v1_5":"BAAI/bge-small-en-v1.5",
    "all_minilm_l6_v2":"sentence-transformers/all-MiniLM-L6-v2",
    "electra_small":"google/electra-small-discriminator",
    "mobilebert":"google/mobilebert-uncased",
}
HF_DEIT={"deit_tiny":"facebook/deit-tiny-patch16-224"}
YOLO_WEIGHTS={
    "yolo11n":"yolo11n.pt",
    "yolo11s":"yolo11s.pt",
    "yolov10n":"yolov10n.pt",
    "yolov8n":"yolov8n.pt",
}


def keras_recipe(name,random_weights):
    maker=getattr(tf.keras.applications,KERAS_APPS[name])
    model=maker(weights=None if random_weights else "imagenet",input_shape=(224,224,3))

    def factory():
        return tf.lite.TFLiteConverter.from_keras_model(model)

    def rep():
        for _ in range(50):
            yield [np.random.rand(1,224,224,3).astype("float32")*255]

    return factory,rep


def encoder_recipe(model,seq_len=128):
    params=inspect.signature(model.call).parameters
    names=[n for n in ("input_ids","attention_mask","token_type_ids") if n in params]
    specs=[tf.TensorSpec([1,seq_len],tf.int32,name=n) for n in names]

    @tf.function(input_signature=specs)
    def f(*args):
        return model(dict(zip(names,args)))["last_hidden_state"]

    cf=f.get_concrete_function()

    def factory():
        return tf.lite.TFLiteConverter.from_concrete_functions([cf],model)

    return factory,None


def deit_recipe(model):
    @tf.function(input_signature=[tf.TensorSpec([1,224,224,3],tf.float32,name="image")])
    def f(image):
        return model(pixel_values=tf.transpose(image,[0,3,1,2])).logits

    cf=f.get_concrete_function()

    def factory():
        return tf.lite.TFLiteConverter.from_concrete_functions([cf],model)

    return factory,None


def export_yolo(name,out_dir):
    from ultralytics import YOLO

    paths=[]
    model=YOLO(YOLO_WEIGHTS[name])
    for precision in ("FP32","INT8"):
        if precision=="FP32":
            src=model.export(format="tflite",imgsz=320)
        else:
            src=model.export(format="tflite",imgsz=320,int8=True,data="coco8.yaml")
        if not os.path.exists(str(src)):
            raise RuntimeError("ultralytics returned "+str(src)+" which is not a file")
        dst=os.path.join(out_dir,name+"_"+precision.lower()+".tflite")
        shutil.copy(str(src),dst)
        paths.append(dst)
    return paths


def export_one(name,out_dir,random_weights):
    if name in YOLO_WEIGHTS:
        return export_yolo(name,out_dir)

    if name in KERAS_APPS:
        factory,rep=keras_recipe(name,random_weights)
    elif name in HF_ENCODERS:
        from transformers import TFAutoModel
        model=TFAutoModel.from_pretrained(HF_ENCODERS[name],from_pt=True)
        factory,rep=encoder_recipe(model)
    elif name in HF_DEIT:
        from transformers import TFAutoModelForImageClassification
        model=TFAutoModelForImageClassification.from_pretrained(HF_DEIT[name],from_pt=True)
        factory,rep=deit_recipe(model)
    else:
        raise RuntimeError(name+" has no automated export recipe")

    paths=[]
    for precision in ("FP32","INT8"):
        c=factory()
        if precision=="INT8":
            c.optimizations=[tf.lite.Optimize.DEFAULT]
            if rep is not None:
                c.representative_dataset=rep
        data=c.convert()
        dst=os.path.join(out_dir,name+"_"+precision.lower()+".tflite")
        with open(dst,"wb") as f:
            f.write(data)
        paths.append(dst)
    return paths


def sha256_of(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",default="models/manifest.json")
    parser.add_argument("--out",default="models")
    parser.add_argument("--only",default=None)
    parser.add_argument("--random-weights",action="store_true")
    args=parser.parse_args()

    os.chdir(ROOT)
    os.makedirs(args.out,exist_ok=True)

    with open(args.manifest) as f:
        manifest=json.load(f)

    recipes=[e["base_model"] for e in manifest["models"] if e.get("export") in ("keras","hf_encoder","hf_deit","yolo") and e["precision"]=="FP32"]
    names=args.only.split(",") if args.only else recipes

    hashes={}
    failed=[]
    for name in names:
        print("exporting "+name)
        try:
            paths=export_one(name,args.out,args.random_weights)
        except Exception as e:
            print("  FAILED: "+str(e)[:300])
            failed.append(name)
            continue
        for p in paths:
            key=p.replace("\\","/")
            hashes[key]=sha256_of(p)
            print("  "+key+" "+str(round(os.path.getsize(p)/(1024*1024),1))+" MB")

    for e in manifest["models"]:
        if e["model"] in hashes:
            e["sha256"]=hashes[e["model"]]
    with open(args.manifest,"w") as f:
        json.dump(manifest,f,indent=2)
        f.write("\n")

    skipped=sorted(set(e["base_model"] for e in manifest["models"] if e.get("export") in ("manual","download")))
    print("")
    print(str(len(names)-len(failed))+" exported, "+str(len(failed))+" failed")
    if failed:
        print("failed: "+", ".join(failed))
    print("not exported by this script (manual or direct download): "+", ".join(skipped))
    print("Next: upload models/*.tflite to a GitHub Release and set release_base_url in "+args.manifest)

    raise SystemExit(1 if failed else 0)
