import torch

from MMIB.config import include_self_message, msg_dim


def aggregate_messages(
    messages,
    comm_matrix,
    receiver_idx,
    channel_noise_std: float = 0.0,
    packet_drop_prob: float = 0.0,
):
    num_agents = len(messages)
    acc = None
    weight_sum = 0.0
    for sender_idx in range(num_agents):
        if sender_idx == receiver_idx:
            continue
        weight = float(comm_matrix[sender_idx][receiver_idx])
        if weight <= 0:
            continue
        msg = messages[sender_idx]
        if packet_drop_prob > 0 and torch.rand((), device=msg.device).item() < packet_drop_prob:
            continue
        if channel_noise_std > 0:
            msg = msg + torch.randn_like(msg) * channel_noise_std
        acc = msg * weight if acc is None else acc + msg * weight
        weight_sum += weight
    if acc is None:
        return torch.zeros_like(messages[receiver_idx])
    return acc / max(weight_sum, 1e-8)


def recompute_messages(h_all, agents, comm_mat, quant_std, chan_std, drop_prob, algo):
    batch_size, num_agents, _ = h_all.shape
    if algo == "indep":
        msg_all = torch.zeros(batch_size, num_agents, msg_dim, device=h_all.device)
        raw = torch.zeros_like(msg_all)
        return msg_all, raw

    if not torch.isfinite(h_all).all():
        h_all = torch.nan_to_num(h_all, nan=0.0, posinf=50.0, neginf=-50.0)
    h_all = torch.clamp(h_all, -50.0, 50.0)
    if not torch.isfinite(comm_mat).all():
        comm_mat = torch.nan_to_num(comm_mat, nan=0.0, posinf=1.0, neginf=0.0)
    comm_mat = torch.clamp(comm_mat, 0.0, 1.0)

    raw = agents[0].encode_msg(h_all.reshape(batch_size * num_agents, -1)).reshape(batch_size, num_agents, msg_dim)
    if not torch.isfinite(raw).all():
        raw = torch.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=-1.0)
    raw = torch.clamp(raw, -1.0, 1.0)
    m_hat = raw + torch.randn_like(raw) * quant_std if quant_std > 0 else raw
    if not torch.isfinite(m_hat).all():
        m_hat = torch.nan_to_num(m_hat, nan=0.0, posinf=1.0, neginf=-1.0)
    m_hat = torch.clamp(m_hat, -1.0, 1.0)

    if include_self_message:
        weights = comm_mat
    else:
        eye = torch.eye(num_agents, device=comm_mat.device).unsqueeze(0)
        weights = comm_mat * (1 - eye)

    eye = torch.eye(num_agents, device=comm_mat.device).unsqueeze(0)
    external_links = 1.0 - eye
    drop_prob = min(max(float(drop_prob), 0.0), 1.0)
    if drop_prob > 0:
        # Keep local self information intact; packet loss applies only to transmitted links.
        keep_external = (torch.rand_like(weights) >= drop_prob).to(weights.dtype)
        weights = weights * (eye + external_links * keep_external)

    expanded_msg = m_hat.unsqueeze(2).expand(batch_size, num_agents, num_agents, m_hat.size(-1))
    if chan_std > 0:
        # Channel corruption is likewise applied only to inter-agent transmissions.
        channel_noise = torch.randn_like(expanded_msg) * chan_std * external_links.unsqueeze(-1)
        msg_link = (expanded_msg + channel_noise) * weights.unsqueeze(-1)
    else:
        msg_link = expanded_msg * weights.unsqueeze(-1)

    denom = weights.sum(dim=1).clamp(min=1e-8)
    num = msg_link.sum(dim=1)
    msg_all = num / denom.unsqueeze(-1)
    if not torch.isfinite(msg_all).all():
        msg_all = torch.nan_to_num(msg_all, nan=0.0, posinf=1.0, neginf=-1.0)
    msg_all = torch.clamp(msg_all, -1.0, 1.0)
    return msg_all, raw
