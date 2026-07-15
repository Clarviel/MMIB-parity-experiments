import torch


def quantize_messages(msgs, quant_noise_std: float):
    if quant_noise_std <= 0:
        return msgs
    return [m + torch.randn_like(m) * quant_noise_std for m in msgs]
