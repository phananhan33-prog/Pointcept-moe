_base_ = ["../_base_/dataset/s3dis.py", "../_base_/default_runtime.py"]

# ==============================================================================
# 1. 全局训练设置 (恢复为 Base 阶段的高标准)
# ==============================================================================
epoch = 3000 # [恢复] 完整的 3000 Epoch，保证收敛
eval_epoch = 100  # 验证100次
save_epoch = 100  # 每 100 轮保存一次检查点
batch_size = 6  # [恢复] 原始 Batch Size (如果爆显存，请调小此处!)
num_worker = 16  # 根据 CPU 核心数调整
enable_amp = True  # 强制开启混合精度，节省显存
empty_cache = True

# ==============================================================================
# 2. 模型设置 (MoE 架构 + 增量逻辑)
# ==============================================================================
model = dict(
    type="MoESegmentor",  # [修改] 使用我们修改过、强制返回 Logits 的 Segmentor
    num_classes=13,
    backbone_out_channels=64,
    backbone=dict(
        type="PT-v3-MoE",
        in_channels=6,
        order=["z", "z-trans", "hilbert", "hilbert-trans"],
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(32, 64, 128, 256, 512),
        enc_num_head=(2, 4, 8, 16, 32),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),  
        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 64, 128, 256),
        dec_num_head=(4, 4, 8, 16),
        dec_patch_size=(1024, 1024, 1024, 1024),
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        shuffle_orders=True,
        pre_norm=True,
        enable_rpe=False,
        enable_flash=True,
        upcast_attention=False,
        upcast_softmax=False,
        pdnorm_bn=False,
        pdnorm_ln=False,
        pdnorm_decouple=True,
        pdnorm_adaptive=False,
        # --- MoE 特有设置 ---
        enable_moe=True,
        moe_num_experts=4,
        moe_lora_r=8,
        moe_dict=dict(
            num_new_experts=0  # Task 1 新增 1 个专家
        )
    ),
    criteria=[
        dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1),
        dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=-1), # 可选：开启 Lovasz Loss 提升 mIoU
    ],
)

#==============================================================================
#3. 增量训练器设置 (关键)
#==============================================================================
train = dict(
    type="IncrementalTrainer",
    incremental_phase="base",  # "base" 或 "incremental"
    base_ckpt_path=None,  # [请修改] 你的 Base 权重路径
    num_base_classes=10,
    num_new_classes=0,
    distill_weight=0,  # Logits 蒸馏权重
    distill_temperature=0,  # 蒸馏温度参数
    lb_weight=0.01,  # 负载均衡损失权重
    routing_distill_weight=0,  # 路由蒸馏权重
)

# train = dict(
#     type="IncrementalTrainer",
#     incremental_phase="incremental",  # "base" 或 "incremental"
#     base_ckpt_path="exp/s3dis/semseg-pt-v3m1-0-base/model/model_best.pth",  # [请修改] 你的 Base 权重路径
#     num_base_classes=10,
#     num_new_classes=3,
#     distill_weight=10.0,  # Logits 蒸馏权重
#     distill_temperature=2.0,  # 蒸馏温度参数
#     lb_weight=0.01,  # 负载均衡损失权重
#     routing_distill_weight=1.0,  # 路由蒸馏权重
# )

# ==============================================================================
# 4. 优化器与调度器 (恢复为 Base 阶段的 OneCycleLR)
# ==============================================================================
optimizer = dict(type="AdamW", lr=0.006, weight_decay=0.05)
scheduler = dict(
    type="OneCycleLR",
    max_lr=[0.006, 0.0006],
    pct_start=0.05,
    anneal_strategy="cos",
    div_factor=10.0,
    final_div_factor=1000.0,
)
param_dicts = [dict(keyword="block", lr=0.0006)]

# ==============================================================================
# 5. Hooks 配置 (使用增量学习专用评估器)
# ==============================================================================
# [关键修改] 使用 IncrementalSemSegEvaluator 替代 SemSegEvaluator
# 这会让 mIoU 只计算当前阶段已训练的类别，避免未训练类别拉低平均值
hooks = [
    dict(type="CheckpointLoader"),
    dict(type="ModelHook"),
    dict(type="IterationTimer", warmup_iter=2),
    dict(type="InformationWriter"),
    dict(type="IncrementalSemSegEvaluator"),  # [修改] 替换 SemSegEvaluator
    dict(type="CheckpointSaver", save_freq=None),
    dict(type="PreciseEvaluator", test_last=False),
]

# ==============================================================================
# 6. 数据增强 (恢复为 Base 阶段的强增强 + 高精度 Grid)
# ==============================================================================
dataset_type = "S3DISDataset"
data_root = "data/s3dis"

data = dict(
    num_classes=13,
    ignore_index=-1,
    names=[
        "ceiling", "floor", "wall", "beam", "column", "window", "door",
        "table", "chair", "sofa", "bookcase", "board", "clutter",
    ],
    train=dict(
        type=dataset_type,
        split=("Area_1", "Area_2", "Area_3", "Area_4", "Area_6"),
        data_root=data_root,
        transform=[
            # [关键] 确保新类别可见
            dict(type="MaskIncremental", max_class_id=10, ignore_index=-1),

            # --- 以下是 Base 阶段的完整强增强 ---
            dict(type="CenterShift", apply_z=True),
            dict(type="RandomDropout", dropout_ratio=0.2, dropout_application_ratio=0.2),
            dict(type="RandomRotate", angle=[-1, 1], axis="z", center=[0, 0, 0], p=0.5),
            dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="x", p=0.5),
            dict(type="RandomRotate", angle=[-1 / 64, 1 / 64], axis="y", p=0.5),
            dict(type="RandomScale", scale=[0.9, 1.1]),
            dict(type="RandomFlip", p=0.5),
            dict(type="RandomJitter", sigma=0.005, clip=0.02),

            # [恢复] 耗时但有效的颜色与几何增强
            dict(type="ChromaticAutoContrast", p=0.2, blend_factor=None),
            dict(type="ChromaticTranslation", p=0.95, ratio=0.05),
            dict(type="ChromaticJitter", p=0.95, std=0.05),

            # [恢复] 高精度网格 (0.02)
            dict(
                type="GridSample",
                grid_size=0.02,  # 注意：如果 OOM，请先改这里为 0.04
                hash_type="fnv",
                mode="train",
                return_grid_coord=True,
            ),
            dict(type="SphereCrop", sample_rate=0.6, mode="random"),
            dict(type="SphereCrop", point_max=204800, mode="random"),
            dict(type="CenterShift", apply_z=False),
            dict(type="NormalizeColor"),
            dict(type="ToTensor"),
            dict(
                type="Collect",
                keys=("coord", "grid_coord", "segment"),
                feat_keys=("color", "normal"),
            ),
        ],
        test_mode=False,
    ),
    val=dict(
        type=dataset_type,
        split="Area_5",
        data_root=data_root,
        transform=[
            dict(type="CenterShift", apply_z=True),
            dict(type="Copy", keys_dict={"segment": "origin_segment"}),
            
            # [关键] 验证时也要屏蔽不活跃类别
            dict(type="MaskIncremental", max_class_id=10, ignore_index=-1),
            
            dict(
                type="GridSample",
                grid_size=0.02,  # 保持与训练一致
                hash_type="fnv",
                mode="train",
                return_grid_coord=True,
                return_inverse=True,
            ),
            dict(type="CenterShift", apply_z=False),
            dict(type="NormalizeColor"),
            dict(type="ToTensor"),
            dict(
                type="Collect",
                keys=("coord", "grid_coord", "segment", "origin_segment", "inverse"),
                feat_keys=("color", "normal"),
            ),
        ],
        test_mode=False,
    ),
    test=dict(
        type=dataset_type,
        split="Area_5",
        data_root=data_root,
        transform=[
            dict(type="CenterShift", apply_z=True),
            
            # [关键] 测试时也要屏蔽不活跃类别
            dict(type="MaskIncremental", max_class_id=10, ignore_index=-1),
            
            dict(type="NormalizeColor"),
        ],
        test_mode=True,
        test_cfg=dict(
            voxelize=dict(
                type="GridSample",
                grid_size=0.02,
                hash_type="fnv",
                mode="test",
                return_grid_coord=True,
            ),
            crop=None,
            post_transform=[
                dict(type="CenterShift", apply_z=False),
                dict(type="ToTensor"),
                dict(
                    type="Collect",
                    keys=("coord", "grid_coord", "index"),
                    feat_keys=("color", "normal"),
                ),
            ],
            aug_transform=[
                [dict(type="RandomScale", scale=[0.9, 0.9])],
                [dict(type="RandomScale", scale=[0.95, 0.95])],
                [dict(type="RandomScale", scale=[1, 1])],
                [dict(type="RandomScale", scale=[1.05, 1.05])],
                [dict(type="RandomScale", scale=[1.1, 1.1])],
                [dict(type="RandomScale", scale=[0.9, 0.9]), dict(type="RandomFlip", p=1)],
                [dict(type="RandomScale", scale=[0.95, 0.95]), dict(type="RandomFlip", p=1)],
                [dict(type="RandomScale", scale=[1, 1]), dict(type="RandomFlip", p=1)],
                [dict(type="RandomScale", scale=[1.05, 1.05]), dict(type="RandomFlip", p=1)],
                [dict(type="RandomScale", scale=[1.1, 1.1]), dict(type="RandomFlip", p=1)],
            ],
        ),
    ),
)