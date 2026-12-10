"""Offline CUDA checks on synthetic tensors. No dataset, downloads or optimizer."""
import platform
from importlib.metadata import version


def check_cuda():
    import torch
    from transformers import BertConfig, BertForTokenClassification

    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable with torch {torch.__version__}")
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    x = torch.arange(16, device=device, dtype=torch.float32).reshape(4, 4)
    if not torch.equal((x @ x.T).cpu(), x.cpu() @ x.cpu().T):
        raise RuntimeError("CUDA matrix multiplication failed")
    report = {
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": version("transformers"), "tokenizers": version("tokenizers"),
        "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu": props.name, "total_bytes": props.total_memory,
        "capability": list(torch.cuda.get_device_capability(device)),
        "compiled_arches": torch.cuda.get_arch_list(), "matmul": "pass",
        "seed": 42, "model": "random BertForTokenClassification, BERT-base dimensions",
        "input": "synthetic", "optimizer_steps": 0, "runs": [],
    }
    cfg = BertConfig(vocab_size=30522, hidden_size=768, num_hidden_layers=12,
                     num_attention_heads=12, intermediate_size=3072, num_labels=21)
    model = BertForTokenClassification(cfg).to(device).train()
    ids = torch.randint(1000, cfg.vocab_size, (2, 128), device=device)
    labels = torch.randint(0, cfg.num_labels, ids.shape, device=device)
    labels[:, (0, -1)] = -100
    attention = torch.ones_like(ids)
    report["input_shape"] = list(ids.shape)
    report["parameters"] = sum(p.numel() for p in model.parameters())
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for amp in (False, True):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp):
            output = model(input_ids=ids, attention_mask=attention, labels=labels)
            loss = output.loss
        if output.logits.shape != (*ids.shape, cfg.num_labels):
            raise RuntimeError("Unexpected BERT logits shape")
        if amp and output.logits.dtype != amp_dtype:
            raise RuntimeError("AMP did not cast the classifier output")
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite BERT loss")
        loss.backward()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
        for name, param in (("encoder", model.bert.encoder.layer[0].attention.self.query.weight),
                            ("classifier", model.classifier.weight)):
            if param.grad is None or not torch.isfinite(param.grad).all() or not param.grad.any():
                raise RuntimeError(f"Missing, zero or non-finite {name} gradient")
        report["runs"].append({"amp": amp, "logits_dtype": str(output.logits.dtype),
                               "loss_finite": True, "encoder_and_head_gradients": "pass",
                               "peak_allocated_bytes": peak})
        del output, loss
    return report
