"""Experimental scaled FP8 packets for intra-node ring reduction."""

import torch
import torch.nn.functional as F


def packet_pack(x):
    maximum = torch.finfo(torch.float8_e4m3fn).max
    scale = (x.abs().amax() / maximum).clamp_min(torch.finfo(torch.float32).tiny).reshape(1)
    encoded = (x / scale).clamp(-maximum, maximum).to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.cat([encoded, scale.view(torch.uint8)])


def packet_unpack(packet):
    scale = packet[-4:].view(torch.float32)
    return packet[:-4].view(torch.float8_e4m3fn).float() * scale


def fp8_payload_bytes(elements, world):
    chunk = (elements + 4 * world - 1) // (4 * world) * 4
    return 2 * (world - 1) * (chunk + 4)


def fp8_ring_sum(x, exchange, rank, world):
    chunk = (x.numel() + 4 * world - 1) // (4 * world) * 4
    flat = x.reshape(-1).float()
    parts = list(F.pad(flat, (0, chunk * world - flat.numel())).split(chunk))
    previous, next_rank = (rank - 1) % world, (rank + 1) % world
    received = torch.empty(chunk + 4, dtype=torch.uint8, device=x.device)
    for step in range(world - 1):
        source, destination = (rank - step) % world, (rank - step - 1) % world
        packet = packet_pack(parts[source])
        exchange(received, packet, next_rank, previous)
        parts[destination] = parts[destination] + packet_unpack(received)
    owned = (rank + 1) % world
    packet = packet_pack(parts[owned])
    parts[owned] = packet_unpack(packet)
    for step in range(world - 1):
        destination = (rank - step) % world
        exchange(received, packet, next_rank, previous)
        parts[destination] = packet_unpack(received)
        packet, received = received, packet
    return x.copy_(torch.cat(parts)[:x.numel()].view_as(x))
