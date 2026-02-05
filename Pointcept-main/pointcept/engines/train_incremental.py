import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import os
from collections import OrderedDict
import pointcept.utils.comm as comm

# [修复] 引入构建损失函数的工具
from pointcept.models.losses import build_criteria

# 适配 TRAINERS 导入路径
try:
    from pointcept.engines.train import TRAINERS, Trainer
except ImportError:
    from pointcept.engines.defaults import TRAINERS, Trainer

from pointcept.engines.defaults import create_ddp_model
from pointcept.utils.logger import get_root_logger


# 保持 load_checkpoint 不变
def load_checkpoint(model, filename, strict=True):
    """
    加载模型权重，自动处理 DDP 的 'module.' 前缀不匹配问题。
    """
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"Checkpoint file not found: {filename}")

    logger = get_root_logger()
    logger.info(f"Loading checkpoint from {filename}")

    checkpoint = torch.load(filename, map_location="cpu")

    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    is_model_ddp = hasattr(model, "module")

    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith("module.") and not is_model_ddp:
            name = k[7:]
        elif not k.startswith("module.") and is_model_ddp:
            name = "module." + k
        else:
            name = k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict, strict=strict)
    return model


@TRAINERS.register_module("IncrementalTrainer")
class IncrementalTrainer(Trainer):
    def __init__(self, cfg):
        super().__init__(cfg)

        # [修复] 1. 确保 Device 存在
        if not hasattr(self, "device"):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # [修复 2] 手动初始化 Criterion (修复 ConfigDict 报错)
        if not hasattr(self, "criterion"):
            # 优先查找 cfg.model.criteria (你的配置实际位置)，如果找不到再找 cfg.criteria
            if hasattr(cfg, "model") and hasattr(cfg.model, "criteria"):
                criteria_cfg = cfg.model.criteria
            elif hasattr(cfg, "criteria"):
                criteria_cfg = cfg.criteria
            else:
                raise AttributeError(
                    "Could not find 'criteria' in config! Checked 'cfg.model.criteria' and 'cfg.criteria'.")

            self.criterion = build_criteria(criteria_cfg)
            if hasattr(self.criterion, "cuda"):
                self.criterion.to(self.device)

        self.incremental_phase = cfg.train.get("incremental_phase", "base")
        self.distill_weight = cfg.train.get("distill_weight", 0.0)
        self.distill_temperature = cfg.train.get("distill_temperature", 2.0)
        self.lb_weight = cfg.train.get("lb_weight", 0.01)  # 负载均衡损失权重
        self.routing_distill_weight = cfg.train.get("routing_distill_weight", 1.0)  # 路由蒸馏权重

        # [新增] 输出当前任务的类别信息
        self.log_task_info()

        if self.incremental_phase == "incremental":
            self.setup_incremental_phase()

    def log_task_info(self):
        """
        根据当前阶段 (Base/Incremental) 输出训练的类别数和具体名称
        """
        logger = get_root_logger()
        all_names = self.cfg.data.get("names", [])

        # 获取配置中的类别划分
        num_base = self.cfg.train.get("num_base_classes", 10)
        num_new = self.cfg.train.get("num_new_classes", 3)

        logger.info("=" * 60)
        if self.incremental_phase == "base":
            # Base 阶段：只训练前 num_base 类
            logger.info(f"Task: BASE TRAINING PHASE (Task 0)")
            logger.info(f"Training Range: Class 0 - {num_base - 1} (Total: {num_base})")

            if all_names:
                current_names = all_names[:num_base]
                logger.info(f"Active Classes: {current_names}")
                # 检查是否遗漏了 MaskIncremental
                logger.info("Note: Ensure 'MaskIncremental' transform is active to filter out other classes.")

        elif self.incremental_phase == "incremental":
            # Incremental 阶段：训练 num_base + num_new
            total = num_base + num_new
            logger.info(f"Task: INCREMENTAL TRAINING PHASE (Task 1)")
            logger.info(f"Base Classes: 0 - {num_base - 1}")
            logger.info(f"New Classes : {num_base} - {total - 1} (Total New: {num_new})")

            if all_names:
                new_names = all_names[num_base:total]
                logger.info(f"New Class Names: {new_names}")
        logger.info("=" * 60)

    def setup_incremental_phase(self):
        logger = get_root_logger()
        logger.info(f"[{self.incremental_phase.upper()} PHASE] Initializing Incremental Setup...")

        # [修复] 强制使用 GPU，避免 device 混乱
        device = torch.device("cuda")
        self.device = device  # 更新类属性

        # 获取原始模型 (解包 DDP)
        raw_model = self.model.module if hasattr(self.model, "module") else self.model

        # --- A. 加载 Base 权重 ---
        base_ckpt = self.cfg.train.get("base_ckpt_path", None)
        if base_ckpt and os.path.exists(base_ckpt):
            load_checkpoint(raw_model, base_ckpt, strict=True)
        else:
            logger.warning("No base_ckpt_path provided! Model initialized randomly.")

        # --- B. 构建 Teacher 模型 ---
        if self.distill_weight > 0:
            logger.info("Building Frozen Teacher Model for Distillation...")
            self.teacher_model = copy.deepcopy(raw_model)
            for param in self.teacher_model.parameters():
                param.requires_grad = False
            self.teacher_model.eval()
            self.teacher_model.to(device)  # 使用本地定义的 device

        # --- C. 扩展专家 ---
        logger.info("Expanding Student Model Experts...")
        if hasattr(raw_model, "expand_experts"):
            num_new = self.cfg.model.backbone.moe_dict.get("num_new_experts", 1)
            raw_model.expand_experts(num_new=num_new)
        else:
            logger.error("Model does not support 'expand_experts'! Check model type.")

        # --- D. 重建 DDP 和 优化器 ---
        if comm.get_world_size() > 1:
            logger.info("Re-wrapping model with DDP due to parameter changes...")
            self.model = create_ddp_model(
                raw_model.to(device),
                broadcast_buffers=False,
                find_unused_parameters=self.cfg.find_unused_parameters
            )
        else:
            # [关键修复]：单卡模式下，必须显式调用 .to(device) 将新参数从 CPU 搬运到 GPU
            logger.info("Moving expanded model to GPU...")
            self.model = raw_model.to(device)

        logger.info("Re-building Optimizer for Incremental Parameters...")
        self.optimizer = self.build_optimizer()

        # 打印参数统计
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        logger.info(f"Ready. Trainable Params: {trainable} / {total} ({(trainable / total):.1%})")

    def run_step(self):
        # [修改] 统一 Base 和 Incremental 的逻辑，不再调用 super().run_step()

        # 获取数据
        data_dict = self.comm_info["input_dict"]

        # 1. 数据预处理 / 搬运到 GPU
        if hasattr(self, "preprocess_input"):
            data_dict = self.preprocess_input(data_dict)
        else:
            for key in data_dict.keys():
                if isinstance(data_dict[key], torch.Tensor):
                    data_dict[key] = data_dict[key].cuda(non_blocking=True)

        self.optimizer.zero_grad()

        # 2. Teacher Forward (仅在 Incremental 阶段且有 Teacher 时运行)
        teacher_out = None
        if hasattr(self, "teacher_model"):
            with torch.no_grad():
                with torch.amp.autocast('cuda', enabled=False):
                    teacher_out = self.teacher_model(data_dict)

        # 3. Student Forward (Base/Inc 阶段通用)
        with torch.amp.autocast('cuda', enabled=self.cfg.enable_amp):
            output_dict = self.model(data_dict)

            # 获取预测值
            pred = output_dict.get("seg_logits", output_dict.get("logits", None))

            if pred is None:
                raise KeyError(f"Model output keys: {output_dict.keys()}. Expect 'seg_logits'.")

            # 4. 手动计算 CrossEntropy Loss
            # criterion 返回标量 Tensor 或 字典，需要统一处理
            loss_res = self.criterion(pred, data_dict["segment"])

            # 如果 criterion 返回的是字典(如 Pointcept 默认)，取 "loss"
            # 如果返回的是 Tensor，直接用
            if isinstance(loss_res, dict):
                base_loss = loss_res["loss"]
            else:
                base_loss = loss_res

            # 初始化 total_loss
            total_loss = base_loss
            loss_dict = {"loss": base_loss}

            # 5. 蒸馏 Loss 计算 (仅在 Incremental 阶段运行)
            if hasattr(self, "teacher_model") and teacher_out is not None:
                t_logits = teacher_out.get("seg_logits", teacher_out.get("logits", None))

                if pred is not None and t_logits is not None:
                    num_base = self.cfg.train.num_base_classes
                    T = self.distill_temperature

                    s_base = pred[:, :num_base]
                    t_base = t_logits[:, :num_base].detach()

                    # 使用 KL 散度进行知识蒸馏
                    s_soft = F.log_softmax(s_base / T, dim=-1)
                    t_soft = F.softmax(t_base / T, dim=-1)
                    distill_loss = F.kl_div(s_soft, t_soft, reduction='batchmean') * (T ** 2)

                    total_loss = total_loss + self.distill_weight * distill_loss
                    loss_dict["distill_loss"] = distill_loss

                # 6. 路由蒸馏 (保持旧专家的路由分布稳定)
                student_routing = output_dict.get("routing_weights", None)
                teacher_routing = teacher_out.get("routing_weights", None)

                if student_routing is not None and teacher_routing is not None:
                    # 只对旧专家位置做蒸馏
                    routing_loss = 0
                    for s_r, t_r in zip(student_routing, teacher_routing):
                        num_old_experts = t_r.shape[-1]
                        s_old = F.log_softmax(s_r[:, :num_old_experts], dim=-1)
                        t_old = F.softmax(t_r.detach(), dim=-1)
                        routing_loss = routing_loss + F.kl_div(s_old, t_old, reduction='batchmean')

                    routing_loss = routing_loss / len(student_routing)
                    total_loss = total_loss + self.routing_distill_weight * routing_loss
                    loss_dict["routing_distill_loss"] = routing_loss

            # 7. 负载均衡损失 (应用于所有阶段)
            lb_loss = output_dict.get("lb_loss", None)
            if lb_loss is not None and self.lb_weight > 0:
                total_loss = total_loss + self.lb_weight * lb_loss
                loss_dict["lb_loss"] = lb_loss

                # [关键修复] 将细分 Loss 显式写入 Storage，以便在终端日志中显示
                # InformationWriter 会读取这些 key 并打印
                if comm.get_rank() == 0:  # <--- [修改] 使用 comm.get_rank()
                    # 记录总 Loss (这会让日志显示 "Loss: xxx")
                    self.storage.put_scalar("loss", total_loss.item())

                    # 记录分项 Loss (这会让日志显示 "distill: xxx" 等)
                    if "distill_loss" in loss_dict:
                        self.storage.put_scalar("distill", loss_dict["distill_loss"].item())
                    if "routing_distill_loss" in loss_dict:
                        self.storage.put_scalar("rout", loss_dict["routing_distill_loss"].item())
                    if "lb_loss" in loss_dict:
                        self.storage.put_scalar("lb", loss_dict["lb_loss"].item())

        # Backward
        if self.cfg.enable_amp:
            self.scaler.scale(total_loss).backward()
            self.scaler.unscale_(self.optimizer)
            if self.cfg.clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.clip_grad
                )
            self.scaler.step(self.optimizer)
            
            # [关键修复] OneCycleLR 需要在每个 step 后调用 scheduler.step()
            # 处理 AMP 中可能跳过 optimizer.step 的情况
            scale = self.scaler.get_scale()
            self.scaler.update()
            if self.scheduler is not None and scale <= self.scaler.get_scale():
                self.scheduler.step()
        else:
            total_loss.backward()
            if self.cfg.clip_grad is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.clip_grad
                )
            self.optimizer.step()
            # [关键修复] 每个 step 无条件调用 scheduler.step()
            if self.scheduler is not None:
                self.scheduler.step()

        # 更新最终总 Loss 到字典中以便日志记录
        loss_dict["loss"] = total_loss

        # 将 loss_dict 存储到 comm_info 中 (保留，作为 Pointcept 标准接口的 fallback)
        self.comm_info["model_output_dict"] = loss_dict

        return loss_dict