"""CBDM and Adaptive-CBDM for medical class-incremental learning.

The fixed CBDM configuration follows the newest reference paper:
"Addressing Imbalance for Class Incremental Learning in Medical Image
Classification" (Hao et al., ACM MM 2024 / arXiv:2407.13768).

Research setup used in this repository:
- baseline: CBDM fixed loss weighting
  L = L_cbc + lambda_d * L_dm + lambda_k * L_kd
- proposed method: Adaptive-CBDM
  L = L_cbc(alpha_t) + lambda_d(t) * L_dm + lambda_k(t) * L_kd

The architecture is deliberately kept paper-aligned:
- single ResNet-18 feature extractor;
- cosine-normalized classifier with a learned post-scaling factor;
- rehearsal memory with a fixed number of exemplars per class;
- no LO2LN/DER dynamic branch expansion in this CBDM model.
"""

import collections
import logging
import math

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from tqdm import tqdm

from inclearn.lib import factory, network, utils
from inclearn.models.icarl import ICarl
from inclearn.models.base import IncrementalLearner

logger = logging.getLogger(__name__)


class CBDM(ICarl):
    """CBDM baseline with optional adaptive loss weighting."""

    def __init__(self, args):
        IncrementalLearner.__init__(self)

        self._disable_progressbar = args.get("no_progressbar", False)
        self._device = args["device"][0]
        self._multiple_devices = args["device"]

        self._opt_name = args["optimizer"]
        self._lr = args["lr"]
        self._weight_decay = args["weight_decay"]
        self._n_epochs = args["epochs"]
        self._scheduling = args["scheduling"]
        self._lr_decay = args["lr_decay"]
        self._eval_every_x_epochs = args.get("eval_every_x_epochs")
        self._early_stopping = args.get("early_stopping", {})

        self._memory_size = args["memory_size"]
        self._fixed_memory = args["fixed_memory"]
        self._herding_selection = args.get("herding_selection", {"type": "icarl"})
        self._n_classes = 0
        self._validation_percent = args["validation"]
        self._eval_type = args.get("eval_type", "cnn")

        self._dist_loss = args.get("distillation_loss", {}) or {}
        self._cil_balanced_loss = args.get("cil_balanced_loss", {}) or {}
        self._distribution_margin_loss = args.get("distribution_margin_loss", {}) or {}
        self._classification_loss = args.get("classification_loss", {}) or {}
        self._adaptive_loss = args.get("adaptive_loss", {}) or {}
        self._weight_generation = args.get("weight_generation")
        self._groupwise_factors = args.get("groupwise_factors", {}) or {}

        self._network = network.BasicNet(
            args["convnet"],
            convnet_kwargs=args.get("convnet_config", {}),
            classifier_kwargs=args.get("classifier_config", {"type": "cosine"}),
            postprocessor_kwargs=args.get("postprocessor_config", {}),
            device=self._device,
            return_features=True,
            extract_no_act=True,
            classifier_no_act=True,
        )

        self._old_model = None
        self._data_memory, self._targets_memory = None, None
        self._class_means = None
        self._herding_indexes = []
        self._last_results = None
        self._epoch_metrics = collections.defaultdict(list)

        # Counts for Eq. (2) and Eq. (10).
        self._samples_per_cls = None
        self._original_samples_per_cls = None

        # Fixed coefficients from CBDM paper. They become dynamic only when
        # adaptive_loss.enabled is true.
        self._base_alpha = float(self._cil_balanced_loss.get("alpha", 1.0))
        self._base_lambda_k = float(self._dist_loss.get("factor", 1.0))
        self._base_lambda_d = float(self._distribution_margin_loss.get("factor", 0.0))
        self._current_alpha = self._base_alpha
        self._current_lambda_k = self._base_lambda_k
        self._current_lambda_d = self._base_lambda_d
        self._adaptive_ema = {}
        self._current_epoch = 0

        self._args = args
        self._args.setdefault("_logs", {})

    # ------------------------------------------------------------------
    # Generic helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _is_enabled(cfg):
        return bool((cfg or {}).get("enabled", False))

    @staticmethod
    def _clamp(value, lo, hi):
        return max(float(lo), min(float(hi), float(value)))

    def _ema(self, key, value, decay=None):
        decay = float(self._adaptive_loss.get("ema", 0.9) if decay is None else decay)
        value = float(value)
        if key not in self._adaptive_ema:
            self._adaptive_ema[key] = value
        else:
            self._adaptive_ema[key] = decay * self._adaptive_ema[key] + (1.0 - decay) * value
        return self._adaptive_ema[key]

    def _reset_coefficients(self):
        self._base_alpha = float(self._cil_balanced_loss.get("alpha", 1.0))
        self._base_lambda_k = float(self._dist_loss.get("factor", 1.0))
        self._base_lambda_d = float(self._distribution_margin_loss.get("factor", 0.0))
        self._current_alpha = self._base_alpha
        self._current_lambda_k = self._base_lambda_k
        self._current_lambda_d = self._base_lambda_d
        self._adaptive_ema = {}

    # ------------------------------------------------------------------
    # Task lifecycle
    # ------------------------------------------------------------------
    def _gen_weights(self):
        if self._weight_generation:
            utils.add_new_weights(
                self._network,
                self._weight_generation if self._task != 0 else "basic",
                self._n_classes,
                self._task_size,
                self.inc_dataset,
            )
        else:
            self._network.add_classes(self._task_size)

    def _before_task(self, train_loader, val_loader):
        self._n_old_classes = self._n_classes
        self._gen_weights()
        self._n_classes += self._task_size
        self._reset_coefficients()

        print("Now {} examplars per class.".format(self._memory_per_class))

        all_targets = np.asarray(self.inc_dataset.targets_train)
        original_counts = np.zeros(self._n_classes, dtype=np.float32)
        dhat_counts = np.zeros(self._n_classes, dtype=np.float32)

        for c in range(self._n_classes):
            original_counts[c] = float(np.sum(all_targets == c))

        if self._n_old_classes > 0:
            dhat_counts[:self._n_old_classes] = float(self._memory_per_class)
        for c in range(self._n_old_classes, self._n_classes):
            dhat_counts[c] = original_counts[c]

        print("Now {} training samples per class.".format(dhat_counts))

        self._samples_per_cls = torch.tensor(dhat_counts, dtype=torch.float32, device=self._device)
        self._original_samples_per_cls = torch.tensor(original_counts, dtype=torch.float32, device=self._device)

        params = self._get_optimizer_parameters()
        self._optimizer = factory.get_optimizer(params, self._opt_name, self._lr, self._weight_decay)
        self._scheduler = factory.get_lr_scheduler(
            self._scheduling,
            self._optimizer,
            self._n_epochs,
            lr_decay=self._lr_decay,
        )

        self._args["_logs"].setdefault("alpha", []).append(float(self._current_alpha))
        self._args["_logs"].setdefault("lambda_d", []).append(float(self._current_lambda_d))
        self._args["_logs"].setdefault("lambda_k", []).append(float(self._current_lambda_k))

    def _get_optimizer_parameters(self):
        if not self._groupwise_factors:
            return self._network.parameters()

        params = []
        groups = self._network.get_group_parameters()
        for group_name, group_params in groups.items():
            if group_params is None:
                continue
            factor = self._groupwise_factors.get(group_name, 1.0)
            if isinstance(factor, list):
                factor = factor[0] if self._task == 0 else factor[1]
            if factor == 0.0:
                continue
            params.append({"params": group_params, "lr": self._lr * factor})
            logger.info("Group: %s, lr: %s.", group_name, self._lr * factor)
        return params if params else self._network.parameters()

    def _train_task(self, train_loader, val_loader):
        for p in self._network.parameters():
            if p.requires_grad:
                p.register_hook(lambda grad: torch.clamp(grad, -5.0, 5.0))
        self._training_step(train_loader, val_loader, 0, self._n_epochs)

    def _training_step(self, train_loader, val_loader, initial_epoch, nb_epochs, record_bn=True, clipper=None):
        best_epoch, best_acc = -1, -1.0
        wait = 0
        training_network = self._network if len(self._multiple_devices) == 1 else nn.DataParallel(self._network, self._multiple_devices)

        for epoch in range(initial_epoch, nb_epochs):
            self._current_epoch = epoch
            self._metrics = collections.defaultdict(float)

            prog_bar = tqdm(
                train_loader,
                disable=self._disable_progressbar,
                ascii=True,
                bar_format="{desc}: {percentage:3.0f}% | {n_fmt}/{total_fmt} | {rate_fmt}{postfix}",
            )
            for i, input_dict in enumerate(prog_bar, start=1):
                inputs = input_dict["inputs"].to(self._device)
                targets = input_dict["targets"].to(self._device)
                memory_flags = input_dict["memory_flags"].to(self._device)

                self._optimizer.zero_grad()
                outputs = training_network(inputs)
                loss = self._compute_loss(inputs, outputs, targets, memory_flags)

                if not utils.check_loss(loss):
                    raise ValueError("A loss is NaN: {}".format(self._metrics))

                loss.backward()
                self._optimizer.step()

                if clipper:
                    training_network.apply(clipper)

                self._metrics["loss"] += loss.item()
                logits = outputs["logits"]
                self._metrics["acc"] += (targets == logits.argmax(dim=1)).float().mean().item()
                self._print_metrics(prog_bar, epoch, nb_epochs, i)

            self._log_adaptive_coefficients()

            if self._disable_progressbar:
                self._print_metrics(None, epoch, nb_epochs, i)

            if self._scheduler:
                self._scheduler.step(epoch)

            if self._eval_every_x_epochs and epoch != 0 and epoch % self._eval_every_x_epochs == 0:
                self._network.eval()
                self._data_memory, self._targets_memory, self._herding_indexes, self._class_means = self.build_examplars(
                    self.inc_dataset, self._herding_indexes
                )
                ypred, ytrue = self._eval_task(val_loader)
                acc = 100 * round((ypred == ytrue).sum() / len(ytrue), 3)
                logger.info("Val accuracy: %s", acc)
                self._network.train()

                if acc > best_acc:
                    best_epoch, best_acc, wait = epoch, acc, 0
                else:
                    wait += 1
                if self._early_stopping and self._early_stopping.get("patience", math.inf) <= wait:
                    logger.warning("Early stopping!")
                    break

        if self._eval_every_x_epochs:
            logger.info("Best accuracy reached at epoch %s with %s%%.", best_epoch, best_acc)

    def _after_task_intensive(self, inc_dataset):
        self._data_memory, self._targets_memory, self._herding_indexes, self._class_means = self.build_examplars(
            inc_dataset, self._herding_indexes
        )

    def _after_task(self, inc_dataset):
        self._old_model = self._network.copy().freeze().to(self._device)
        self._network.on_task_end()

    def _log_adaptive_coefficients(self):
        if not self._is_enabled(self._adaptive_loss):
            return
        self._args["_logs"].setdefault("adaptive_alpha_history", []).append(float(self._current_alpha))
        self._args["_logs"].setdefault("adaptive_lambda_d_history", []).append(float(self._current_lambda_d))
        self._args["_logs"].setdefault("adaptive_lambda_k_history", []).append(float(self._current_lambda_k))

    # ------------------------------------------------------------------
    # Evaluation and memory
    # ------------------------------------------------------------------
    def _eval_task(self, data_loader):
        if self._eval_type == "cnn":
            ypred, ytrue = [], []
            for input_dict in data_loader:
                ytrue.append(input_dict["targets"].numpy())
                inputs = input_dict["inputs"].to(self._device)
                logits = self._network(inputs)["logits"].detach()
                logits = self._network.post_process(logits)
                ypred.append(F.softmax(logits, dim=-1).cpu().numpy())
            ypred = np.concatenate(ypred)
            ytrue = np.concatenate(ytrue)
            self._last_results = (ypred, ytrue)
            return ypred, ytrue
        if self._eval_type == "nme":
            return super()._eval_task(data_loader)
        raise ValueError(self._eval_type)

    def get_memory(self):
        return self._data_memory, self._targets_memory

    # ------------------------------------------------------------------
    # Losses: fixed CBDM and adaptive-CBDM
    # ------------------------------------------------------------------
    def _compute_loss(self, inputs, outputs, targets, memory_flags):
        features = outputs["raw_features"]
        logits = self._network.post_process(outputs["logits"])

        # Update coefficients before computing this batch loss. The update uses
        # current prediction statistics only, so it does not need gradients.
        self._update_adaptive_coefficients(logits.detach(), targets, memory_flags)

        use_cbc = bool(self._cil_balanced_loss.get("enabled", False))
        apply_pretrain = bool(self._cil_balanced_loss.get("apply_to_pretrain", False))
        if (not use_cbc) or (self._task == 0 and not apply_pretrain):
            clf_loss = F.cross_entropy(logits, targets)
        else:
            clf_loss = self._cil_balanced_classification_loss(logits, targets)
        loss = clf_loss
        self._metrics["clf"] += clf_loss.item()

        if self._old_model is not None:
            with torch.no_grad():
                old_outputs = self._old_model(inputs)
                old_logits = self._old_model.post_process(old_outputs["logits"])

            if self._current_lambda_k > 0:
                kd_loss = self._knowledge_distillation_loss(logits, old_logits)
                loss = loss + self._current_lambda_k * kd_loss
                self._metrics["kd"] += (self._current_lambda_k * kd_loss).item()

            if self._distribution_margin_loss.get("enabled", True) and self._current_lambda_d > 0:
                dm_loss = self._distribution_margin_loss_value(features, targets, memory_flags)
                loss = loss + self._current_lambda_d * dm_loss
                self._metrics["dm"] += (self._current_lambda_d * dm_loss).item()

        self._metrics["alpha"] += float(self._current_alpha)
        self._metrics["lambda_d"] += float(self._current_lambda_d)
        self._metrics["lambda_k"] += float(self._current_lambda_k)
        return loss

    def _cil_balanced_classification_loss(self, logits, targets):
        """Eq. (7): CE on logits adjusted by class frequency and gamma."""
        eps = 1e-12
        counts = self._samples_per_cls[:self._n_classes].clamp_min(1.0)
        freqs = counts / counts.sum().clamp_min(eps)

        gamma = torch.ones_like(freqs)
        if self._n_old_classes > 0:
            gamma[:self._n_old_classes] = float(self._current_alpha)

        adjusted_logits = logits + torch.log(freqs.clamp_min(eps)).view(1, -1)
        adjusted_logits = adjusted_logits + torch.log(gamma.clamp_min(eps)).view(1, -1)
        return F.cross_entropy(adjusted_logits, targets)

    def _knowledge_distillation_loss(self, logits, old_logits):
        """Eq. (11): L1 distance between old-class logits of current and old model."""
        old_current = logits[:, :self._n_old_classes]
        old_target = old_logits[:, :self._n_old_classes]
        return torch.abs(old_current - old_target.detach()).sum(dim=1).mean()

    def _distribution_margin_loss_value(self, features, targets, memory_flags):
        """Eq. (9) and Eq. (10), applied only to memory samples M_{t-1}."""
        zero = torch.tensor(0.0, device=features.device)
        if self._n_old_classes == 0:
            return zero

        mem_mask = memory_flags.bool() & (targets < self._n_old_classes)
        if mem_mask.sum() == 0:
            return zero

        margin = float(self._distribution_margin_loss.get("margin", 0.4))
        noise_std = float(self._distribution_margin_loss.get("noise_std", 1.0))
        reduction = self._distribution_margin_loss.get("reduction", "mean")

        h = F.normalize(features[mem_mask], p=2, dim=1)
        y = targets[mem_mask]
        weights = F.normalize(self._network.classifier.weights[:self._n_classes], p=2, dim=1)

        # Eq. (10): inherent class ratio among all seen classes.
        q = self._original_samples_per_cls[:self._n_classes].clamp_min(1.0)
        ratios = q / q.sum().clamp_min(1e-12)
        eta = torch.randn_like(weights) * noise_std
        w_hat = F.normalize(weights + eta * ratios.view(-1, 1), p=2, dim=1)

        pos_w = weights[y]
        pos_score = (h * pos_w).sum(dim=1, keepdim=True)
        new_w_hat = w_hat[self._n_old_classes:self._n_classes]
        neg_dist_score = h.matmul(new_w_hat.t())

        inter = torch.clamp(neg_dist_score - pos_score + margin, min=0.0)

        own_dist_score = (w_hat[y] * pos_w).sum(dim=1)
        sample_pos_score = pos_score.squeeze(1)
        intra = torch.clamp(own_dist_score - sample_pos_score, min=0.0)

        if reduction == "sum":
            return inter.sum() + intra.sum()
        return inter.mean() + intra.mean()

    # ------------------------------------------------------------------
    # Adaptive loss weighting, used only by the proposed method.
    # ------------------------------------------------------------------
    def _update_adaptive_coefficients(self, logits, targets, memory_flags):
        if not self._is_enabled(self._adaptive_loss):
            return
        if self._task == 0 or self._n_old_classes <= 0:
            return
        if self._current_epoch < int(self._adaptive_loss.get("warmup_epochs", 0)):
            return

        probs = F.softmax(logits[:, :self._n_classes], dim=1)
        old_mask = targets < self._n_old_classes
        new_mask = targets >= self._n_old_classes

        if old_mask.any():
            old_conf = probs[old_mask, targets[old_mask]].mean().item()
        else:
            old_conf = 0.0
        if new_mask.any():
            new_conf = probs[new_mask, targets[new_mask]].mean().item()
        else:
            new_conf = old_conf

        # Positive when new-class confidence dominates old-class confidence.
        bias_pressure = max(0.0, new_conf - old_conf)
        bias_pressure = self._ema("bias_pressure", bias_pressure)

        # Old classes are represented only by memory. This ratio increases when
        # the current batch is dominated by new samples.
        old_seen = float(old_mask.float().mean().item()) if targets.numel() else 0.0
        imbalance_pressure = 1.0 - old_seen
        imbalance_pressure = self._ema("imbalance_pressure", imbalance_pressure)

        pressure = self._clamp(0.5 * bias_pressure + 0.5 * imbalance_pressure, 0.0, 1.0)

        alpha_cfg = self._adaptive_loss.get("adaptive_alpha", {}) or {}
        if self._is_enabled(alpha_cfg):
            # Lower alpha gives stronger emphasis to old classes in Eq. (7).
            gain = float(alpha_cfg.get("gain", 0.5))
            lo = float(alpha_cfg.get("min", 0.1))
            hi = float(alpha_cfg.get("max", 0.9))
            self._current_alpha = self._clamp(self._base_alpha - gain * pressure, lo, hi)

        kd_cfg = self._adaptive_loss.get("adaptive_kd", {}) or {}
        if self._is_enabled(kd_cfg):
            gain = float(kd_cfg.get("gain", 0.5))
            lo = float(kd_cfg.get("min", 0.05))
            hi = float(kd_cfg.get("max", 2.0))
            self._current_lambda_k = self._clamp(self._base_lambda_k * (1.0 + gain * pressure), lo, hi)

        dm_cfg = self._adaptive_loss.get("adaptive_margin", {}) or {}
        if self._is_enabled(dm_cfg):
            gain = float(dm_cfg.get("gain", 0.5))
            lo = float(dm_cfg.get("min", 0.05))
            hi = float(dm_cfg.get("max", 2.0))
            self._current_lambda_d = self._clamp(self._base_lambda_d * (1.0 + gain * pressure), lo, hi)
