import os
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

_SHAPE_DEBUG_COUNTER = 0


def _shape_debug_enabled() -> bool:
    v = os.environ.get("PANST3R_SHAPE_DEBUG", "0").strip().lower()
    return v not in {"0", "false", "off", "no"}


def _shape_debug_max() -> int:
    raw = os.environ.get("PANST3R_SHAPE_DEBUG_MAX", "50").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 50


def _shape_debug_print(stage: str, **shapes) -> None:
    global _SHAPE_DEBUG_COUNTER
    if not _shape_debug_enabled():
        return
    if _SHAPE_DEBUG_COUNTER >= _shape_debug_max():
        return
    rank = os.environ.get("RANK", "0")
    parts = []
    for k, v in shapes.items():
        if v is None:
            parts.append(f"{k}=None")
        elif hasattr(v, "shape"):
            parts.append(f"{k}={tuple(v.shape)}")
        else:
            parts.append(f"{k}={v}")
    print(f"[shape-debug][metric][rank={rank}] {stage}: " + ", ".join(parts))
    _SHAPE_DEBUG_COUNTER += 1


class MetricEvaluator(nn.Module):
	"""
	Metric evaluator for relation field prediction (binary segmentation).
	- mIoU (mean over masks): intersection / union
	- accuracy (mean over masks): recall = tp / (tp + fn), aligned with RelationField get_iou

	Assumptions:
	  gt_masks: (B, num_rel_pairs, N_views, H, W)  (binary {0,1} or bool)
	  pred_masks: (B*num_rel_pairs*N_views, h, w)  (logits, BEFORE sigmoid)  
	"""
	def __init__(self, metric_names: list, threshold: float = 0.5, eps: float = 1e-6,
				 align_corners: bool = False, non_binary: bool = True, ignore_index: int = -1):
		super().__init__()
		self.threshold_list = [0.15, 0.3, 0.5, 0.7]
		self.threshold_list_negative_canonicals = [0.3, 0.5, 0.6, 0.7, 0.8]
		self.metric_names = []
		for threshold in self.threshold_list:
			self.metric_names.append(f"mIoU_{threshold}_open_vocab")
			self.metric_names.append(f"accuracy_{threshold}_open_vocab")
			self.metric_names.append(f"mIoU_{threshold}_open_vocab_multi_predicate")
			self.metric_names.append(f"accuracy_{threshold}_open_vocab_multi_predicate")
		for threshold in self.threshold_list_negative_canonicals:
			self.metric_names.append(f"mIoU_{threshold}_open_vocab_negative_canonicals")
			self.metric_names.append(f"accuracy_{threshold}_open_vocab_negative_canonicals")
		self.metric_names.append("mIoU_semantic_segmentation")
		self.metric_names.append("accuracy_semantic_segmentation")
		self.metric_names.append("mIoU_semantic_segmentation_multi_predicate")
		self.metric_names.append("accuracy_semantic_segmentation_multi_predicate")
		self.eps = eps
		self.align_corners = align_corners
		self.non_binary = non_binary
		self.ignore_index = ignore_index
		self.predicate_embeds = None
		self.negative_canonicals = {}

	# TODO: increase batch dimension for evaluation ; now 1.
	# No batch dimension for evaluation
	@torch.no_grad()
	def forward(self, batch, outputs, classes=None, visualize_path="", eval_iter=0, model=None):
		print("[DEBUG] eval_iter =", eval_iter)
		pred_masks = outputs["relout"] # (N, D, H, W)
		_shape_debug_print(
			"metric_forward_entry",
			pred_masks=pred_masks,
			eval_iter=eval_iter,
			visualize_path=visualize_path,
			output_keys=list(outputs.keys()),
		)
		
		"""
		(1) open-vocab segmentation:
			compute cosine similarity between pred_masks and given predicate_embed (single)
			if the result similarity is greater than threshold, then the pixel is considered as 1 (mask). else 0.
			compare masked region with GT mask
		(2) closed-vocab semantic segmentation:
			compute cosine similarity between pred_masks and self.predicate_embeds (vocab set, indeed.)
			argmax over the similarity to get the predicted class
			compare masked region with GT mask
		"""

		predicate_embed_batch = batch["predicate_embeds"] # (1, N, 1024)
		predicate_indices_batch = batch["predicate_indices_batch"] # (1, N, n_max_verbs_for_pair)

		gt_binary_masks= batch["o_masks"].to(pred_masks.device) # (1, N, H, W)
		gt_labels = batch["verb_label_batch"].to(pred_masks.device) # (1, N, H, W)
		_shape_debug_print(
			"metric_forward_batch_inputs",
			predicate_embed_batch=predicate_embed_batch,
			predicate_indices_batch=predicate_indices_batch,
			gt_binary_masks=gt_binary_masks,
			gt_labels=gt_labels,
			predicate_embeds=self.predicate_embeds,
		)
		predicate_embed_batch = predicate_embed_batch.to(pred_masks.device) # (1, N, 1024)
		if self.predicate_embeds is not None:
			self.predicate_embeds = self.predicate_embeds.to(pred_masks.device) # (n_verbs, 1024)
		_shape_debug_print(
			"metric_forward_device_sync",
			pred_masks=pred_masks,
			predicate_embed_batch=predicate_embed_batch,
			predicate_embeds=self.predicate_embeds,
		)

		def unwrap_model(model):
			return model.module if hasattr(model, "module") else model

		model = unwrap_model(model)
		_shape_debug_print(
			"metric_forward_model",
			model_type=type(model).__name__,
			has_predicate_projector=(getattr(model, "predicate_projector", None) is not None),
		)

		if getattr(model, "predicate_projector", None) is not None:
			predicate_embed_batch = model.predicate_projector(predicate_embed_batch)
			if self.predicate_embeds is not None and self.predicate_embeds.shape[-1] == 1024:
				self.predicate_embeds = model.predicate_projector(self.predicate_embeds)
			_shape_debug_print(
				"metric_forward_projector_output",
				predicate_embed_batch=predicate_embed_batch,
				predicate_embeds=self.predicate_embeds,
			)
		# (1) open-vocab segmentation:
		result = {}
		result_open_vocab, vis_open_vocab, sim_map = self.compute_open_vocab_segmentation(
			pred_masks,
			predicate_embed_batch,
			gt_binary_masks,
			threshold_list=self.threshold_list,
		)
		result_open_vocab_canonical_phrases, vis_open_vocab_canonical_phrases, sim_map_canonical_phrases = self.compute_open_vocab_segmentation(pred_masks, 
																predicate_embed_batch, 
																gt_binary_masks,
																use_negative_canonicals=True,
																threshold_list=self.threshold_list_negative_canonicals)
		result_open_vocab_multi_predicate = self.compute_open_vocab_segmentation_multi_predicate(pred_masks, 
																								predicate_indices_batch, 
																								gt_binary_masks)
		for k, v in result_open_vocab.items():
			result[k + "_open_vocab"] = v
		for k, v in result_open_vocab_canonical_phrases.items():
			result[k + "_open_vocab_negative_canonicals"] = v
		for k, v in result_open_vocab_multi_predicate.items():
			result[k + "_open_vocab_multi_predicate"] = v
		_shape_debug_print(
			"metric_forward_open_vocab_result",
			open_vocab_keys=list(result_open_vocab.keys()),
			open_vocab_multi_predicate_keys=list(result_open_vocab_multi_predicate.keys()),
		)

		# (2) closed-vocab semantic segmentation:
		result_semantic_segmentation, vis_semantic_segmentation = self.compute_semantic_segmentation(pred_masks, gt_labels)
		result_semantic_segmentation_multi_predicate = self.compute_semantic_segmentation_multi_predicate(pred_masks, gt_labels, predicate_indices_batch)

		for k, v in result_semantic_segmentation.items():
			result[k] = v
		for k, v in result_semantic_segmentation_multi_predicate.items():
			result[k] = v
		_shape_debug_print(
			"metric_forward_semantic_result",
			semantic_keys=list(result_semantic_segmentation.keys()),
			semantic_multi_predicate_keys=list(result_semantic_segmentation_multi_predicate.keys()),
		)

		img = batch["images"][0] # (N, C, H, W)
		gt_mask = batch["o_masks"][0] # (# ref, # views, H, W)
		query_mask = batch["s_masks"][0] # (# ref, # views, H, W)
		anno_key = batch["anno_key_batch"][0]
		if isinstance(anno_key, list):
			anno_key = anno_key[0]
		_shape_debug_print("metric_forward_visual_inputs", img=img, gt_mask=gt_mask, query_mask=query_mask)

		# (3) visualize results of open-vocab segmentation
		os.makedirs(visualize_path, exist_ok=True)
		for threshold in self.threshold_list:
			os.makedirs(os.path.join(visualize_path, f"open_vocab_{threshold}"), exist_ok=True)
			miou = result_open_vocab[f'mIoU_{threshold}']
			acc = result_open_vocab[f'accuracy_{threshold}']
			vis_pred = vis_open_vocab[f"pred_{threshold}"]
			save_path = os.path.join(visualize_path, f"open_vocab_{threshold}", f"miou{miou:0.3f}_acc{acc:0.3f}_iter{eval_iter:03d}_{anno_key}.png")
			_shape_debug_print(
				"metric_forward_save_open_vocab",
				threshold=threshold,
				vis_pred=vis_pred,
				save_path=save_path,
			)
			self.visualize_pred_and_gt(img, vis_pred, gt_mask, query_mask, save_path)

		for threshold in self.threshold_list_negative_canonicals:
			os.makedirs(os.path.join(visualize_path, f"open_vocab_{threshold}_negative_canonicals"), exist_ok=True)
			miou = result_open_vocab_canonical_phrases[f'mIoU_{threshold}']
			acc = result_open_vocab_canonical_phrases[f'accuracy_{threshold}']
			vis_pred = vis_open_vocab_canonical_phrases[f"pred_{threshold}"]
			save_path = os.path.join(visualize_path, f"open_vocab_{threshold}_negative_canonicals", f"miou{miou:0.3f}_acc{acc:0.3f}_iter{eval_iter:03d}_{anno_key}.png")
			self.visualize_pred_and_gt(img, vis_pred, gt_mask, query_mask, save_path)

		self.visualize_heatmap_and_gt(
			img, sim_map, gt_mask, query_mask, visualize_path, anno_key, eval_iter, variant="cosine_similarity"
		)
		self.visualize_heatmap_and_gt(
			img,
			sim_map_canonical_phrases,
			gt_mask,
			query_mask,
			visualize_path,
			anno_key,
			eval_iter,
			variant="negative_canonical",
		)

		# (4) visualize results of closed-vocab semantic segmentation
		os.makedirs(os.path.join(visualize_path, "semantic_segmentation"), exist_ok=True)
		miou_semantic_seg = result_semantic_segmentation["mIoU_semantic_segmentation"]
		acc_semantic_seg = result_semantic_segmentation["accuracy_semantic_segmentation"]
		vis_semantic_seg = vis_semantic_segmentation["semantic_segmentation"][0]
		anno_key = batch["anno_key_batch"][0]
		if isinstance(anno_key, list):
			anno_key = anno_key[0]
		save_path = os.path.join(visualize_path, "semantic_segmentation", f"miou{miou_semantic_seg:0.3f}_acc{acc_semantic_seg:0.3f}_iter{eval_iter:03d}_{anno_key}.png")
		_shape_debug_print(
			"metric_forward_save_semantic",
			vis_semantic_seg=vis_semantic_seg,
			save_path=save_path,
		)
		self.visualize_pred_and_gt(img, vis_semantic_seg, gt_mask, query_mask, save_path)
		_shape_debug_print("metric_forward_exit", result_keys=list(result.keys()))

		return result

	# Batch forward for evaluation with batch_size=N
	@torch.no_grad()
	def batch_forward(self, batch, outputs, classes=None, visualize_path="", eval_iter=0, model=None):
		"""
		Batch forward for evaluation with batch_size=N.

		Process each batch item separately via forward(), then aggregate metrics.
		Visualizes each batch item in separate subdirectories.

		Key insight:
		  - batch has shape (B, ...) with B batch items
		  - outputs["relout"] is (BN, D, H, W) where N=num views
		  - Extract metrics per batch item and average them
		  
		Args:
		  batch: dict containing batch dimension B
		  outputs: dict with 'relout' and other tensors
		  visualize_path: base directory for visualization

		Returns:
		  dict: aggregated metrics (mean across batch items)
		"""
		batch_size = batch["images"].shape[0]  # B

		# predicate_embeds: (B, N, D) -> N views
		# images: (B, N, 3, H, W) -> N views
		num_views = batch["images"].shape[1]  # N

		_shape_debug_print(
			"metric_batch_forward_entry",
			batch_size=batch_size,
			num_views=num_views,
			relout_shape=outputs.get("relout").shape if "relout" in outputs else None,
		)

		# Collect metrics from all batch items
		collected_metrics = {name: [] for name in self.metric_names}

		# Process each batch item separately
		eval_iter_ = batch_size * eval_iter
		relout_reshape = outputs["relout"].reshape([batch_size, num_views, outputs["relout"].shape[1], outputs["relout"].shape[2], outputs["relout"].shape[3]])

		if len(batch["anno_key_batch"]) == 1 and len(batch["anno_key_batch"][0]) == batch_size:
			batch["anno_key_batch"] = batch["anno_key_batch"][0]
		
		for batch_idx in range(batch_size):
			
			# Create single-item outputs dict
			single_outputs = {"relout": relout_reshape[batch_idx]}
			single_batch = {key: val[batch_idx:batch_idx+1] for key, val in batch.items()}
			# Call forward with per-batch visualization directory
			single_result = self.forward(
				single_batch,
				single_outputs,
				classes=classes,
				visualize_path=visualize_path,
				eval_iter=eval_iter_ + batch_idx,
				model=model
			)

			# Collect all metrics from this batch item
			for name, value in single_result.items():
				if name in collected_metrics:
					collected_metrics[name].append(value)

		# Aggregate: compute mean across batch items
		aggregated_result = {}
		for name in self.metric_names:
			if name in collected_metrics and len(collected_metrics[name]) > 0:
				values = collected_metrics[name]
				aggregated_result[name] = sum(values) / len(values)
			else:
				aggregated_result[name] = 0.0

		_shape_debug_print(
			"metric_batch_forward_exit",
			aggregated_result_keys=list(aggregated_result.keys()),
			batch_size=batch_size,
		)

		return aggregated_result


	@torch.no_grad()
	def visualize_pred_and_gt(self, img, pred_mask, gt_mask, query_mask, save_path):
		color_query = np.array([0, 255, 0])
		color_target = np.array([255, 0, 0])

		def _to_img_batch(x):
			if isinstance(x, torch.Tensor):
				x = x.detach().cpu().numpy()
			x = np.asarray(x)
			if x.ndim == 4:
				# (N, C, H, W) -> (N, H, W, C)
				if x.shape[1] == 3:
					return np.transpose(x, (0, 2, 3, 1))
				# (N, H, W, C)
				if x.shape[-1] == 3:
					return x
			elif x.ndim == 3:
				# (C, H, W) -> (1, H, W, C)
				if x.shape[0] == 3:
					return np.transpose(x, (1, 2, 0))[None, ...]
				# (H, W, C) -> (1, H, W, C)
				if x.shape[-1] == 3:
					return x[None, ...]
			raise ValueError(f"Unsupported img shape for visualization: {tuple(x.shape)}")

		def _to_mask_batch(x, name):
			if isinstance(x, torch.Tensor):
				x = x.detach().cpu().numpy()
			x = np.asarray(x)
			if x.ndim == 4:
				# (N, 1, H, W) -> (N, H, W)
				if x.shape[1] == 1:
					return x[:, 0]
				# (N, H, W, 1) -> (N, H, W)
				if x.shape[-1] == 1:
					return x[..., 0]
				raise ValueError(f"Unsupported {name} shape for visualization: {tuple(x.shape)}")
			if x.ndim == 3:
				return x
			if x.ndim == 2:
				return x[None, ...]
			raise ValueError(f"Unsupported {name} shape for visualization: {tuple(x.shape)}")

		def _align_mask_batch(mask_batch, img_batch, name):
			n_img, h_img, w_img = img_batch.shape[:3]
			if mask_batch.shape[0] == 1 and n_img > 1:
				mask_batch = np.repeat(mask_batch, n_img, axis=0)
			elif mask_batch.shape[0] != n_img:
				raise ValueError(
					f"Batch size mismatch for {name}: mask={mask_batch.shape[0]} vs img={n_img}"
				)

			if mask_batch.shape[1:] != (h_img, w_img):
				raise ValueError(
					f"Spatial size mismatch for {name}: mask={tuple(mask_batch.shape[1:])} vs img={(h_img, w_img)}"
				)
			return mask_batch

		img_batch = _to_img_batch(img)
		pred_batch = _to_mask_batch(pred_mask, "pred_mask")
		gt_batch = _to_mask_batch(gt_mask, "gt_mask")
		query_batch = _to_mask_batch(query_mask, "query_mask")

		pred_batch = _align_mask_batch(pred_batch, img_batch, "pred_mask")
		gt_batch = _align_mask_batch(gt_batch, img_batch, "gt_mask")
		query_batch = _align_mask_batch(query_batch, img_batch, "query_mask")

		_shape_debug_print(
			"metric_visualize_input_aligned",
			img_batch=img_batch,
			pred_batch=pred_batch,
			gt_batch=gt_batch,
			query_batch=query_batch,
		)

		pred_panels = []
		gt_panels = []
		for i in range(img_batch.shape[0]):
			img_u8 = (np.clip(img_batch[i], 0.0, 1.0) * 255.0).astype(np.uint8)
			pred_overlay = _overlay_mask(img_u8, pred_batch[i], color_target)
			gt_overlay = _overlay_mask(img_u8, gt_batch[i], color_target)
			pred_overlay = _overlay_mask(pred_overlay, query_batch[i], color_query)
			gt_overlay = _overlay_mask(gt_overlay, query_batch[i], color_query)
			pred_panels.append(pred_overlay)
			gt_panels.append(gt_overlay)

		# 2 x N grid:
		# - first row: N prediction overlays
		# - second row: N GT overlays
		pred_row = np.concatenate(pred_panels, axis=1)
		gt_row = np.concatenate(gt_panels, axis=1)
		concat_img = np.concatenate([pred_row, gt_row], axis=0)
		if np.issubdtype(concat_img.dtype, np.floating) and concat_img.max() <= 1.0:
			concat_img = concat_img * 255.0
		concat_img = np.clip(concat_img, 0, 255).astype(np.uint8)
		Image.fromarray(concat_img).save(save_path)

	@torch.no_grad()
	def visualize_heatmap_and_gt(
		self,
		img,
		sim_map,
		gt_mask,
		query_mask,
		visualize_path,
		anno_key,
		eval_iter,
		variant="cosine_similarity",
	):
		"""
		Save a 3 x N grid: (1) viridis heatmap of sim_map alone, (2) sim_map viridis blended on RGB (alpha=0.5),
		(3) GT (red) and query (green) overlays on RGB. sim_map is (N, H, W) or (N, K, H, W); K>1 uses max over K.
		"""
		from matplotlib import pyplot as plt

		color_query = np.array([0, 255, 0], dtype=np.float32)
		color_target = np.array([255, 0, 0], dtype=np.float32)

		def _to_img_batch(x):
			if isinstance(x, torch.Tensor):
				x = x.detach().cpu().numpy()
			x = np.asarray(x)
			if x.ndim == 4:
				if x.shape[1] == 3:
					return np.transpose(x, (0, 2, 3, 1))
				if x.shape[-1] == 3:
					return x
			elif x.ndim == 3:
				if x.shape[0] == 3:
					return np.transpose(x, (1, 2, 0))[None, ...]
				if x.shape[-1] == 3:
					return x[None, ...]
			raise ValueError(f"Unsupported img shape for visualization: {tuple(x.shape)}")

		def _to_mask_batch(x, name):
			if isinstance(x, torch.Tensor):
				x = x.detach().cpu().numpy()
			x = np.asarray(x)
			if x.ndim == 4:
				if x.shape[1] == 1:
					return x[:, 0]
				if x.shape[-1] == 1:
					return x[..., 0]
				raise ValueError(f"Unsupported {name} shape for visualization: {tuple(x.shape)}")
			if x.ndim == 3:
				return x
			if x.ndim == 2:
				return x[None, ...]
			raise ValueError(f"Unsupported {name} shape for visualization: {tuple(x.shape)}")

		def _align_mask_batch(mask_batch, img_batch, name):
			n_img, h_img, w_img = img_batch.shape[:3]
			if mask_batch.shape[0] == 1 and n_img > 1:
				mask_batch = np.repeat(mask_batch, n_img, axis=0)
			elif mask_batch.shape[0] != n_img:
				raise ValueError(
					f"Batch size mismatch for {name}: mask={mask_batch.shape[0]} vs img={n_img}"
				)
			if mask_batch.shape[1:] != (h_img, w_img):
				raise ValueError(
					f"Spatial size mismatch for {name}: mask={tuple(mask_batch.shape[1:])} vs img={(h_img, w_img)}"
				)
			return mask_batch

		def _img_to_float01(im):
			im = np.asarray(im, dtype=np.float32)
			if im.max() > 1.0:
				im = im / 255.0
			return np.clip(im, 0.0, 1.0)

		if isinstance(sim_map, torch.Tensor):
			sim_map = sim_map.detach().float().cpu()
		else:
			sim_map = torch.as_tensor(np.asarray(sim_map), dtype=torch.float32)
		if sim_map.dim() == 4:
			sim_map = sim_map.max(dim=1).values
		elif sim_map.dim() == 2:
			sim_map = sim_map.unsqueeze(0)
		sim_np = sim_map.numpy()

		img_batch = _to_img_batch(img)
		gt_batch = _to_mask_batch(gt_mask, "gt_mask")
		query_batch = _to_mask_batch(query_mask, "query_mask")
		gt_batch = _align_mask_batch(gt_batch, img_batch, "gt_mask")
		query_batch = _align_mask_batch(query_batch, img_batch, "query_mask")

		cmap = plt.get_cmap("viridis")
		row_heat = []
		row_blend = []
		row_masks = []
		for i in range(img_batch.shape[0]):
			sm = sim_np[i]
			# smn = (sm - sm.min()) / (sm.max() - sm.min() + 1e-8)
			rgba = cmap(np.clip(sm, 0.0, 1.0))
			heat_rgb = (rgba[..., :3] * 255.0).astype(np.uint8)
			row_heat.append(heat_rgb)

			base = _img_to_float01(img_batch[i])
			blend = 0.5 * base + 0.5 * rgba[..., :3]
			row_blend.append((np.clip(blend, 0.0, 1.0) * 255.0).astype(np.uint8))

			base_u8 = (base * 255.0).astype(np.uint8)
			out = _overlay_mask(base_u8, gt_batch[i], color_target)
			out = _overlay_mask(out, query_batch[i], color_query)
			row_masks.append(out)

		def _hstack(row):
			return np.concatenate(row, axis=1) if len(row) > 1 else row[0]

		grid = np.concatenate([_hstack(row_heat), _hstack(row_blend), _hstack(row_masks)], axis=0)
		out_dir = os.path.join(visualize_path, f"heatmap_{variant}")
		os.makedirs(out_dir, exist_ok=True)
		save_file = os.path.join(out_dir, f"iter{eval_iter:03d}_{anno_key}.png")
		Image.fromarray(grid).save(save_file)

	@torch.no_grad()
	def _compute_negative_aware_response(
		self,
		pred_masks: torch.Tensor,          # (N, D, H, W)
		predicate_embed: torch.Tensor,     # (N, D) D = 1024
		temperature: float = 10.0,
	) -> torch.Tensor:
		"""
		Returns:
			if per-sample query: (B, H, W)
			else:                (B, K, H, W)
		"""
		
		query_embeds = predicate_embed
		negative_embeds = np.stack(list(self.negative_canonicals.values()), axis=0) # (3, D)
		negative_embeds = torch.from_numpy(negative_embeds).to(pred_masks.device)
		# negative_embeds = F.normalize(negative_embeds, dim=-1)

		# Negative logits: (B, M, H, W)
		neg_logits = torch.einsum("bdhw,md->bmhw", pred_masks, negative_embeds)

		# Query count matches batch size -> per-sample query
		if query_embeds.shape[0] == pred_masks.shape[0]:
			# (B, H, W)
			pos_logits = torch.einsum("bdhw,bd->bhw", pred_masks, query_embeds)

			# pairwise softmax([pos, neg_i])_pos = sigmoid(pos - neg_i)
			# (B, M, H, W)
			pairwise_query_prob = torch.sigmoid(
				temperature * (pos_logits.unsqueeze(1) - neg_logits)
			)

			# hardest negative
			response = pairwise_query_prob.amin(dim=1)  # (B, H, W)

		else:
			# Cross-query case
			# pos_logits: (B, K, H, W)
			pos_logits = torch.einsum("bdhw,kd->bkhw", pred_masks, query_embeds)

			# broadcast to (B, K, M, H, W)
			pairwise_query_prob = torch.sigmoid(
				temperature * (
					pos_logits.unsqueeze(2) - neg_logits.unsqueeze(1)
				)
			)

			# hardest negative
			response = pairwise_query_prob.amin(dim=2)  # (B, K, H, W)

		return response

	@torch.no_grad()
	def compute_open_vocab_segmentation(self, pred_masks, predicate_embed, gt_binary_labels, save_vis=True, use_negative_canonicals=False, threshold_list:list=[0.15, 0.3, 0.5, 0.7]):
		# This allows just one predicate at a time.
		result = {}
		_shape_debug_print(
			"metric_open_vocab_input",
			pred_masks=pred_masks, # (BN, D, H, W) D = 1024
			predicate_embed=predicate_embed, # (B, N, D) D = 1024
			gt_binary_labels=gt_binary_labels, # (B, N, H, W)
			save_vis=save_vis,
		)
		if predicate_embed.dim() == 1:
			predicate_embed = predicate_embed[None, None, None, :]
		if predicate_embed.dim() == 3:
			predicate_embed = predicate_embed.unsqueeze(1)
		predicate_embed_flatten = predicate_embed.flatten(0, 2) # (N, D)
		# If embed count matches pred batch, compute per-sample similarity (N,H,W).
		# This avoids O(N^2) memory from cross-sample similarity.


		# ### training no use normalization - keep consistency
		# # Normalize
		# predicate_embed_flatten = F.normalize(predicate_embed_flatten, dim=-1)
		# pred_masks = F.normalize(pred_masks, dim=1) # normalize over D dimension

		if use_negative_canonicals:
			pred_masks_cosine_similarity = self._compute_negative_aware_response(pred_masks, predicate_embed_flatten)
		else:
			if predicate_embed_flatten.shape[0] == pred_masks.shape[0]:
				pred_masks_cosine_similarity = torch.einsum('bdhw,bd->bhw', pred_masks, predicate_embed_flatten)
			else:
				pred_masks_cosine_similarity = torch.einsum('bdhw,kd->bkhw', pred_masks, predicate_embed_flatten)
		
		_shape_debug_print(
			"metric_open_vocab_cosine",
			predicate_embed_flatten=predicate_embed_flatten, # (BN, 1024)
			pred_masks_cosine_similarity=pred_masks_cosine_similarity, # (BN, H, W)
		)
		vis_pred = {f"pred_{threshold}": None for threshold in threshold_list} if save_vis else None

		if gt_binary_labels.dim() == 4:
			gt_for_metric = gt_binary_labels.flatten(0, 1)
		elif gt_binary_labels.dim() == 5: # When does it happen ? 
			gt_for_metric = gt_binary_labels.flatten(0, 2)
		

		suffix = ""

		for threshold in threshold_list:
      
			mask_thresholded = (pred_masks_cosine_similarity > threshold).float()
			if mask_thresholded.dim() == 4 and mask_thresholded.shape[1] == 1:
				mask_thresholded = mask_thresholded.squeeze(1)
			_shape_debug_print("metric_open_vocab_threshold", threshold=threshold, mask_thresholded=mask_thresholded)

			# compute mIoU and accuracy, using pred_masks and GT
			mIoU = self.compute_miou(gt_for_metric, mask_thresholded)
			accuracy = self.compute_accuracy(gt_for_metric, mask_thresholded)

			result[f"mIoU_{threshold}{suffix}"] = mIoU
			result[f"accuracy_{threshold}{suffix}"] = accuracy
			if save_vis:
				vis_pred[f"pred_{threshold}{suffix}"] = mask_thresholded.detach().to(dtype=torch.uint8, device="cpu")
		return result, vis_pred, pred_masks_cosine_similarity

	@torch.no_grad()
	def compute_open_vocab_segmentation_multi_predicate(self, pred_masks, predicate_indices, gt_binary_labels):
		_shape_debug_print(
			"metric_open_vocab_multi_input",
			pred_masks=pred_masks,
			predicate_indices=predicate_indices,
			gt_binary_labels=gt_binary_labels,
			predicate_embeds=self.predicate_embeds,
		)
		result_total = {}
		predicate_embeds_flatten = self.predicate_embeds
		if predicate_indices.dim() == 3:
			pred_indices_flatten = predicate_indices.flatten(0, 1)
		elif predicate_indices.dim() == 4:
			pred_indices_flatten = predicate_indices.flatten(0, 2)
		
		for predicate_index in pred_indices_flatten:
			predicate_embeds = [predicate_embeds_flatten[i] for i in predicate_index if i != -1]
			result_batch = {}
			for predicate_embed in predicate_embeds:
				result, _, _ = self.compute_open_vocab_segmentation(pred_masks, predicate_embed, gt_binary_labels, save_vis=False, threshold_list=self.threshold_list)
				for k, v in result.items():
					if k not in result_batch:
						result_batch[k] = []
					result_batch[k].append(v)
			# aggregate [mIoU_*, acc_*] where * is from threshold list
			for k, v in result_batch.items():
				if k not in result_total:
					result_total[k] = []
				for v_ in v:
					result_total[k].append(v_)
		result = {
			k : torch.as_tensor(v, dtype=torch.float32, device=pred_masks.device).mean().item()
			for k, v in result_total.items()
			if len(v) > 0
		}
		return result

	@torch.no_grad()
	def compute_semantic_segmentation(self, pred_masks, gt_labels):
		_shape_debug_print(
			"metric_semantic_input",
			pred_masks=pred_masks,
			gt_labels=gt_labels,
			predicate_embeds=self.predicate_embeds,
		)
		pred_cosine_similarity = torch.einsum('bdhw,kd->bkhw', pred_masks, self.predicate_embeds)
		pred_label = pred_cosine_similarity.argmax(dim=1)
		_shape_debug_print("metric_semantic_prediction", pred_cosine_similarity=pred_cosine_similarity, pred_label=pred_label)
	
		bg_index = self.predicate_embeds.shape[0] - 1 # ignore index
		labels = gt_labels.unique()
		result = {"mIoU_semantic_segmentation": [], "accuracy_semantic_segmentation": []}
		vis_pred = {"semantic_segmentation": []}
		for label in labels:
			if label == bg_index:
				continue
			gt_bin = (gt_labels == label).float()
			pred_bin = (pred_label == label).float()
			if gt_bin.sum() == 0:
				continue

			if gt_bin.dim() == 4:
				gt_bin = gt_bin.flatten(0, 1)
			elif gt_bin.dim() == 5:
				gt_bin = gt_bin.flatten(0, 2)
			
			vis_pred["semantic_segmentation"].append(pred_bin.detach().to(dtype=torch.uint8, device="cpu"))
			mIoU = self.compute_miou(gt_bin, pred_bin)
			accuracy = self.compute_accuracy(gt_bin, pred_bin)
			result["mIoU_semantic_segmentation"].append(mIoU)
			result["accuracy_semantic_segmentation"].append(accuracy)
		
		result["mIoU_semantic_segmentation"] = sum(result["mIoU_semantic_segmentation"]) / len(result["mIoU_semantic_segmentation"])
		result["accuracy_semantic_segmentation"] = sum(result["accuracy_semantic_segmentation"]) / len(result["accuracy_semantic_segmentation"])
		return result, vis_pred

	@torch.no_grad()
	def compute_semantic_segmentation_multi_predicate(self, pred_masks, gt_labels, predicate_indices):
		_shape_debug_print(
			"metric_semantic_multi_input",
			pred_masks=pred_masks,
			gt_labels=gt_labels,
			predicate_indices=predicate_indices,
			predicate_embeds=self.predicate_embeds,
		)
		pred_cosine_similarity = torch.einsum('bdhw,kd->bkhw', pred_masks, self.predicate_embeds) # (B*N*K, C, H, W)
		pred_labels = pred_cosine_similarity.argmax(dim=1) # (B*N*K, H, W)
		_shape_debug_print("metric_semantic_multi_prediction", pred_cosine_similarity=pred_cosine_similarity, pred_labels=pred_labels)
		bg_index = self.predicate_embeds.shape[0] - 1 # ignore index
		result = {"mIoU_semantic_segmentation_multi_predicate": [], "accuracy_semantic_segmentation_multi_predicate": []}
		
		if gt_labels.dim() == 4:
			gt_labels_flatten = gt_labels.flatten(0, 1)
		elif gt_labels.dim() == 5:
			gt_labels_flatten = gt_labels.flatten(0, 2)
		
		if predicate_indices.dim() == 3:
			predicate_indices_flatten = predicate_indices.flatten(0, 1)
		elif predicate_indices.dim() == 4:
			predicate_indices_flatten = predicate_indices.flatten(0, 2)

		for (gt_label, pred_label, predicate_indices) in zip(gt_labels_flatten, pred_labels, predicate_indices_flatten):
			gt_bin = (gt_label != bg_index).float()
			# Create a binary mask: 1 where pred_label is in predicate_indices, 0 otherwise
			# pred_label: (H, W), predicate_indices: (n_max_verbs_for_pair,)
			pred_bin = torch.zeros_like(pred_label, dtype=torch.bool)
			for idx in predicate_indices:
				pred_bin = pred_bin | (pred_label == idx)
			mIoU = self.compute_miou(gt_bin, pred_bin)
			accuracy = self.compute_accuracy(gt_bin, pred_bin)
			result["mIoU_semantic_segmentation_multi_predicate"].append(mIoU)
			result["accuracy_semantic_segmentation_multi_predicate"].append(accuracy)
   
		result["mIoU_semantic_segmentation_multi_predicate"] = sum(result["mIoU_semantic_segmentation_multi_predicate"]) / len(result["mIoU_semantic_segmentation_multi_predicate"])
		result["accuracy_semantic_segmentation_multi_predicate"] = sum(result["accuracy_semantic_segmentation_multi_predicate"]) / len(result["accuracy_semantic_segmentation_multi_predicate"])
		return result

	@torch.no_grad()
	def compute_miou(self, gt_binary_labels, mask_thresholded):
		# Compute mIoU for the given binary labels and mask thresholded.
		gt_binary_labels = gt_binary_labels.long().reshape(gt_binary_labels.shape[0], -1)
		mask_thresholded = mask_thresholded.long().reshape(mask_thresholded.shape[0], -1)
		intersection = (gt_binary_labels & mask_thresholded).sum(dim=1)
		union = (gt_binary_labels | mask_thresholded).sum(dim=1)

		valid_indices = (union > 0)
		intersection = intersection[valid_indices]
		union = union[valid_indices]
		iou = intersection / union
		return iou.mean().item()

	@torch.no_grad()
	def compute_accuracy(self, gt_binary_labels, mask_thresholded):
		# Compute accuracy for the given binary labels and mask thresholded.
		gt_binary_labels = gt_binary_labels.long()
		mask_thresholded = mask_thresholded.long()
		
		tp = (gt_binary_labels & mask_thresholded).sum(dim=1).float()
		fn = (gt_binary_labels & ~mask_thresholded).sum(dim=1).float()
		denom = tp + fn
		valid_indices = (denom > 0)
		tp = tp[valid_indices]
		fn = fn[valid_indices]
		denom = tp + fn
		acc = tp / (denom + self.eps)
		return acc.mean().item()

def _overlay_mask(img, mask, color):
    # Overlay a mask on image with transparency 0.5. Original image preserved outside mask
    if isinstance(mask, torch.Tensor):
        mask = mask.detach().cpu().numpy()
    if isinstance(img, torch.Tensor):
        img = img.detach().cpu().permute(1, 2, 0).numpy()

    mask_np = np.asarray(mask)
    
    if mask_np.ndim == 3:
        mask_np = mask_np.squeeze()
    mask_bool = (mask_np > 0) if mask_np.dtype != np.bool_ else mask_np

    if img.shape[0] == 3:
        img = img.transpose(1, 2, 0)

    # Build colored overlay (mask region = color, rest = 0), then blend with image
    # FIXME:
    # import pdb; pdb.set_trace()
    combined_overlay = np.zeros_like(img)
    combined_overlay[mask_bool] = np.asarray(color, dtype=img.dtype)
    alpha = 0.5
    out = img.copy()
    color = color.reshape(1, 1, -1)
    out[mask_bool] = (1 - alpha) * img[mask_bool] + alpha * color
    return out
