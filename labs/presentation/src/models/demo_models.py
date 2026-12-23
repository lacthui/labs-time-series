"""Models for Seminar Experiment: Baselines (SARIMA, PatchTST) + 4 LLM Branches."""

import re
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def forecast_sarima(
    train_series: np.ndarray,
    horizon: int = 24,
    order: Tuple[int, int, int] = (1, 1, 1),
    seasonal_order: Tuple[int, int, int, int] = (1, 0, 1, 24),
) -> np.ndarray:
    """Baseline 1: Fit SARIMA on train_series and forecast horizon steps ahead."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    model = SARIMAX(
        np.asarray(train_series, dtype=np.float64),
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    preds = fitted.forecast(steps=horizon)
    return np.asarray(preds, dtype=np.float64)


def forecast_patchtst(
    train_series: np.ndarray,
    horizon: int = 24,
    input_size: int = 72,
    max_steps: int = 100,
) -> np.ndarray:
    """Baseline 2: Fit and forecast using PatchTST imported directly from neuralforecast."""
    from neuralforecast import NeuralForecast
    from neuralforecast.models import PatchTST

    series = np.asarray(train_series, dtype=np.float32)
    df_nf = pd.DataFrame(
        {
            "unique_id": "load_series",
            "ds": pd.date_range("2026-06-01 00:00:00", periods=len(series), freq="h"),
            "y": series,
        }
    )

    model = PatchTST(
        h=horizon,
        input_size=input_size,
        patch_len=8,
        stride=4,
        max_steps=max_steps,
        enable_progress_bar=False,
        logger=False,
    )
    nf = NeuralForecast(models=[model], freq="h")
    nf.fit(df=df_nf)
    preds_df = nf.predict()
    return preds_df["PatchTST"].to_numpy(dtype=np.float64)


def _build_sliding_windows(
    series: np.ndarray, lookback: int, horizon: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for i in range(len(series) - lookback - horizon + 1):
        xs.append(series[i : i + lookback])
        ys.append(series[i + lookback : i + lookback + horizon])
    return (
        torch.tensor(np.array(xs), dtype=torch.float32, device=device),
        torch.tensor(np.array(ys), dtype=torch.float32, device=device),
    )


class OneFitsAllGPT2(nn.Module):
    """Branch 2 (Partial Fine-Tuning): Freeze GPT-2 Attention/FFN, train LayerNorm + Patch/Head."""

    def __init__(
        self,
        gpt2_model: nn.Module,
        lookback: int = 72,
        horizon: int = 24,
        patch_len: int = 8,
        stride: int = 4,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.patch_len = patch_len
        self.stride = stride
        self.num_patches = (lookback - patch_len) // stride + 1
        d_model = gpt2_model.config.n_embd

        self.backbone = gpt2_model
        for name, param in self.backbone.named_parameters():
            param.requires_grad = ("ln_" in name)

        self.in_proj = nn.Linear(patch_len, d_model)
        self.head = nn.Linear(self.num_patches * d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp(min=1e-5)
        x_norm = (x - mean) / std
        patches = x_norm.unfold(dimension=1, size=self.patch_len, step=self.stride)
        embeds = self.in_proj(patches)
        hidden = self.backbone(inputs_embeds=embeds).last_hidden_state
        out = self.head(hidden.flatten(start_dim=1))
        return out * std + mean


class TimeLLMGPT2(nn.Module):
    """Branch 3 (Reprogramming): 100% Frozen GPT-2 + Cross-Attention onto text prototypes + PaP."""

    def __init__(
        self,
        gpt2_model: nn.Module,
        lookback: int = 72,
        horizon: int = 24,
        patch_len: int = 8,
        stride: int = 4,
        num_prototypes: int = 64,
    ) -> None:
        super().__init__()
        self.lookback = lookback
        self.horizon = horizon
        self.patch_len = patch_len
        self.stride = stride
        self.num_patches = (lookback - patch_len) // stride + 1
        d_model = gpt2_model.config.n_embd

        self.backbone = gpt2_model
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Text prototypes derived from frozen LLM word embeddings
        with torch.no_grad():
            vocab_embeds = self.backbone.wte.weight[:500].detach().clone()
        self.proto_proj = nn.Linear(vocab_embeds.shape[0], num_prototypes, bias=False)
        self.register_buffer("vocab_embeds", vocab_embeds)

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.reprogram_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=4, batch_first=True)
        self.pap_embed = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        self.head = nn.Linear((self.num_patches + 4) * d_model, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp(min=1e-5)
        x_norm = (x - mean) / std
        patches = x_norm.unfold(dimension=1, size=self.patch_len, step=self.stride)
        q = self.patch_proj(patches)

        # Map vocabulary embeddings to compact V' text prototypes
        prototypes = self.proto_proj(self.vocab_embeds.T).T.unsqueeze(0).expand(x.size(0), -1, -1)
        reprogrammed, _ = self.reprogram_attn(q, prototypes, prototypes)

        pap = self.pap_embed.expand(x.size(0), -1, -1)
        seq = torch.cat([pap, reprogrammed], dim=1)
        hidden = self.backbone(inputs_embeds=seq).last_hidden_state
        out = self.head(hidden.flatten(start_dim=1))
        return out * std + mean


def _fit_and_predict_gpt2_wrapper(
    wrapper: nn.Module,
    train_series: np.ndarray,
    lookback: int,
    horizon: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> np.ndarray:
    series = np.asarray(train_series, dtype=np.float32)
    if len(series) <= lookback + horizon:
        raise ValueError("train_series too short for lookback + horizon")

    x_tensor, y_tensor = _build_sliding_windows(series, lookback, horizon, device)
    wrapper = wrapper.to(device)
    trainable = [p for p in wrapper.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    wrapper.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(wrapper(x_tensor), y_tensor)
        loss.backward()
        opt.step()

    wrapper.eval()
    with torch.no_grad():
        last_win = torch.tensor(series[-lookback:], dtype=torch.float32, device=device).unsqueeze(0)
        return wrapper(last_win).squeeze(0).cpu().numpy().astype(np.float64)


def forecast_one_fits_all(
    train_series: np.ndarray,
    horizon: int = 24,
    lookback: int = 72,
    epochs: int = 15,
    lr: float = 1e-3,
    gpt2_model: Optional[nn.Module] = None,
    device: Optional[str] = None,
) -> np.ndarray:
    """Branch 2: Run One Fits All (GPT4TS) with GPT-2 backbone (6 layers)."""
    if gpt2_model is None:
        from transformers import GPT2Model
        full = GPT2Model.from_pretrained("gpt2")
        full.h = full.h[:6]
        gpt2_model = full
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    wrapper = OneFitsAllGPT2(gpt2_model=gpt2_model, lookback=lookback, horizon=horizon)
    return _fit_and_predict_gpt2_wrapper(wrapper, train_series, lookback, horizon, epochs, lr, dev)


def forecast_time_llm(
    train_series: np.ndarray,
    horizon: int = 24,
    lookback: int = 72,
    epochs: int = 15,
    lr: float = 1e-3,
    gpt2_model: Optional[nn.Module] = None,
    device: Optional[str] = None,
) -> np.ndarray:
    """Branch 3: Run Time-LLM reprogramming with frozen GPT-2 backbone (6 layers)."""
    if gpt2_model is None:
        from transformers import GPT2Model
        full = GPT2Model.from_pretrained("gpt2")
        full.h = full.h[:6]
        gpt2_model = full
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    wrapper = TimeLLMGPT2(gpt2_model=gpt2_model, lookback=lookback, horizon=horizon)
    return _fit_and_predict_gpt2_wrapper(wrapper, train_series, lookback, horizon, epochs, lr, dev)


def build_qwen_prompt(
    history_values: np.ndarray,
    horizon: int = 24,
    context_text: Optional[str] = None,
) -> str:
    """Branch 1 (no context) & Branch 4 (context-aided): Build zero-shot prompt for Qwen2.5."""
    hist_str = ", ".join(f"{v:.1f}" for v in history_values)
    ctx_block = f"\nNgữ cảnh sự kiện đã biết trước giờ dự báo: {context_text}\n" if context_text else "\n"
    return (
        f"Bạn là hệ thống dự báo phụ tải điện (MW) theo giờ.\n"
        f"Lịch sử {len(history_values)} giờ gần nhất: [{hist_str}]."
        f"{ctx_block}"
        f"Hãy dự báo chính xác {horizon} giá trị tiếp theo (chỉ trả về đúng {horizon} số cách nhau bởi dấu phẩy, không giải thích thêm)."
    )


def parse_forecast_numbers(raw_text: str, horizon: int = 24, fallback_value: float = 320.0) -> np.ndarray:
    """Extract horizon numeric predictions from LLM text output with safe length normalization."""
    matches = re.findall(r"-?\d+(?:\.\d+)?", raw_text)
    nums = [float(m) for m in matches[:horizon]]
    if not nums:
        return np.full(horizon, fallback_value, dtype=np.float64)
    while len(nums) < horizon:
        nums.append(nums[-1])
    return np.asarray(nums, dtype=np.float64)


def inspect_bpe_tokenization(tokenizer: object, sample_text: str) -> Dict[str, object]:
    """Inspect how a HuggingFace tokenizer splits numbers into subword tokens."""
    token_ids = tokenizer.encode(sample_text, add_special_tokens=False)
    pieces = [tokenizer.decode([tid]) for tid in token_ids]
    return {"text": sample_text, "num_tokens": len(token_ids), "pieces": pieces}
