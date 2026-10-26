import torch

ckpt = torch.load(
    "../../logs/via_rcsnn_pos_2d_ann_breastmnist_s62_20261024_202303/model.ckpt",
    map_location="cpu",
    weights_only=False,  # Only for checkpoints you trust
)

print(ckpt.keys())
print(ckpt.get("hyper_parameters", {}))