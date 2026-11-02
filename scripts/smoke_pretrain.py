from pathlib import Path
from velarya.env.paths import Paths
from velarya.fm.pretrain import pretrain_fm
R="/mnt/mars-trn"
paths=Paths(data_root=Path(f"{R}/corpus"),cache_root=Path(f"{R}/cache"),shard_root=Path(f"{R}/corpus/shards"),
            manifest_root=Path(f"{R}/corpus/manifests"),checkpoint_root=Path(f"{R}/checkpoints"),
            release_root=Path(f"{R}/releases"),mlflow_uri=f"file:{R}/mlruns")
res=pretrain_fm(
  fm_cfg={"size":"vit_s","objective":"mae","n_mineral_classes":12,"fusion_mode":"attn"},
  train_cfg={"shard_glob":f"{R}/corpus/shards/ctx/*.tar","batch_size":8,"steps_per_epoch":15},
  paths=paths, profile_name="spark", device="cuda", seed=1234, backend="webdataset",
  warm_start_loader=None, mlflow_log=False)
print("checkpoint:",res.checkpoint_path)
print("final loss:",round(res.final_loss,4))
