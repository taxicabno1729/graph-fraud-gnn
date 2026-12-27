#!/usr/bin/env python3
"""Generate a synthetic transaction graph with injected fraud rings (seed 26).

Timeline: 30 days from 2026-11-01 UTC; temporal split at day 15
(2026-11-16T00:00:00Z). Nodes are 4,000 accounts:
  - 2,500 "early" target accounts (created days 0-8, lifetime 16-24 days)
  - 1,460 "late"  target accounts (created days 15-23, lifetime 8-14 days)
  -    40 "exchange" context wallets (created day 0, active all 30 days)

17 fraud rings are injected with labels = ring membership:
  early_only: 7 rings, sizes 8..32, all members early
  bridging:   4 rings, sizes 14..26, half early / half late; cross edges post-T
  late_only:  6 rings, sizes 6..20, all members late
Rings are dense directed communities (a Hamiltonian cycle + ~5 internal edges
per member) with fan-in to a collector, fan-out from a distributor and a rapid
star burst into a hub. Per-ring variants (random, documented in manifest):
  use_round_amounts  p=0.55  (amounts from 100..10,000 USD)
  share_devices      p=0.60  (2-4 devices shared by ring members)
  bursty nickname is always present via the star burst.
Normal accounts also transact with exchanges (40% of background edges; 20% are
exchange -> account withdrawals), merchants (14%) and other accounts (46%).
~4% of regular accounts share a device in pairs, and ~25% use a secondary
device. Merchant accounts are high-degree clean accounts (no ring membership).

Outputs:
    data/accounts.csv       account_id, cohort, role, ring_id, label,
                            created_day, active_end_day, kyc_tier,
                            primary_device, secondary_device
    data/edges.csv          edge_id, src, dst, amount_usd, timestamp, ts_ms,
                            channel, device_id, is_ring_edge, ring_id
    data/graph_manifest.json

    python3 scripts/generate_graph.py
"""
from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

SEED = 26
HORIZON_DAYS = 30.0
SPLIT_DAY = 15.0
START = datetime(2026, 11, 1, tzinfo=timezone.utc)
START_MS = int(START.timestamp() * 1000)
DAY_MS = 86_400_000
T_ISO = (START + timedelta(days=SPLIT_DAY)).strftime("%Y-%m-%dT%H:%M:%SZ")

N_EARLY, N_LATE, N_EXCHANGES = 2500, 1460, 40
RING_SPECS = [
    ("early_only", 8), ("early_only", 10), ("early_only", 12), ("early_only", 15),
    ("early_only", 18), ("early_only", 25), ("early_only", 32),
    ("bridging", 14), ("bridging", 18), ("bridging", 22), ("bridging", 26),
    ("late_only", 6), ("late_only", 8), ("late_only", 10), ("late_only", 12),
    ("late_only", 16), ("late_only", 20),
]
N_EARLY_MERCHANTS, N_LATE_MERCHANTS = 30, 20
BACKGROUND_LAMBDA = {"regular": 7.0, "merchant": 4.0, "ring": 3.0}
BG_CHANNELS = ["app", "card", "p2p", "bank"]
BG_CHANNEL_P = [0.40, 0.25, 0.25, 0.10]
RING_CHANNELS = ["p2p", "app", "bank"]
RING_CHANNEL_P = [0.55, 0.35, 0.10]
ROUND_AMOUNTS = [100.0, 250.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0]


def _pick(rng, options, probs):
    return options[int(rng.choice(len(options), p=probs))]


def main() -> int:
    rng = np.random.default_rng(SEED)
    early_ids = [f"A{i:05d}" for i in range(1, N_EARLY + 1)]
    late_ids = [f"A{i:05d}" for i in range(N_EARLY + 1, N_EARLY + N_LATE + 1)]
    ex_ids = [f"X{i:04d}" for i in range(1, N_EXCHANGES + 1)]

    early_pool = list(early_ids)
    late_pool = list(late_ids)
    rng.shuffle(early_pool)
    rng.shuffle(late_pool)

    ring_of: dict[str, str] = {}
    rings = []
    for idx, (kind, size) in enumerate(RING_SPECS, start=1):
        rid = f"R{idx:02d}"
        if kind == "early_only":
            n_e, n_l = size, 0
        elif kind == "late_only":
            n_e, n_l = 0, size
        else:
            n_e, n_l = size // 2, size - size // 2
        e_members = [early_pool.pop() for _ in range(n_e)]
        l_members = [late_pool.pop() for _ in range(n_l)]
        members = e_members + l_members
        rings.append(
            {
                "ring_id": rid, "kind": kind, "size": size,
                "early_members": e_members, "late_members": l_members,
                "members": members,
                "use_round_amounts": bool(rng.random() < 0.40),
                "share_devices": bool(rng.random() < 0.45),
            }
        )
        for m in members:
            ring_of[m] = rid

    # benign dense clusters (hard negatives): families / small merchant circles
    # that also share devices and transact densely, but with random amounts and
    # no fan-in/fan-out/star-burst motifs. Label 0 (not a ring).
    benign_clusters = []
    benign_of: dict[str, str] = {}
    for coh, n_clusters, pool in (("early", 20, early_pool), ("late", 14, late_pool)):
        for ci in range(n_clusters):
            size = int(rng.integers(4, 9))
            members = [pool.pop() for _ in range(size)]
            cid = f"B{coh[0].upper()}{ci + 1:02d}"
            benign_clusters.append({"cluster_id": cid, "cohort": coh, "members": members})
            for m in members:
                benign_of[m] = cid

    early_merchants = [early_pool.pop() for _ in range(N_EARLY_MERCHANTS)]
    late_merchants = [late_pool.pop() for _ in range(N_LATE_MERCHANTS)]
    mer_early = set(early_merchants)
    mer_late = set(late_merchants)

    # early accounts whose activity continues past the split (test-graph context):
    # all early bridging-ring members + a random 20% of the other early accounts.
    bridge_early = {
        m for r in rings if r["kind"] == "bridging" for m in r["early_members"]
    }
    ext_candidates = [a for a in early_ids if a not in bridge_early]
    n_ext = int(len(ext_candidates) * 0.20)
    ext_random = {
        ext_candidates[int(i)] for i in rng.choice(len(ext_candidates), size=n_ext, replace=False)
    }
    extend_set = bridge_early | ext_random

    # ---------------- accounts ----------------
    created: dict[str, float] = {}
    active_end: dict[str, float] = {}
    cohort: dict[str, str] = {}
    role: dict[str, str] = {}
    kyc: dict[str, int] = {}
    label: dict[str, int] = {}
    primary: dict[str, str] = {}
    secondary: dict[str, str] = {}

    for x in ex_ids:
        cohort[x], role[x], kyc[x], label[x] = "exchange", "exchange", 2, 0
        created[x], active_end[x] = 0.0, HORIZON_DAYS
        primary[x], secondary[x] = f"DX{x[1:]}", ""

    for aid in early_ids + late_ids:
        if aid in ring_of:
            role[aid] = "ring"
        elif aid in mer_early or aid in mer_late:
            role[aid] = "merchant"
        else:
            role[aid] = "regular"
        if aid in ring_of:
            label[aid] = 1
            kyc[aid] = int(rng.choice([0, 1, 2], p=[0.25, 0.45, 0.30]))
        elif role[aid] == "merchant":
            label[aid] = 0
            kyc[aid] = 2
        else:
            label[aid] = 0
            kyc[aid] = int(rng.choice([0, 1, 2], p=[0.12, 0.45, 0.43]))

        if aid in early_ids:
            cohort[aid] = "early"
            c = float(rng.uniform(0.0, 8.0))
            if aid in extend_set:
                active_end[aid] = min(HORIZON_DAYS, c + float(rng.uniform(16.0, 24.0)))
            else:
                active_end[aid] = min(SPLIT_DAY, c + float(rng.uniform(7.0, 14.0)))
        else:
            cohort[aid] = "late"
            c = float(rng.uniform(15.0, 23.0))
            active_end[aid] = min(HORIZON_DAYS, c + float(rng.uniform(8.0, 14.0)))
        created[aid] = c
        primary[aid] = f"D{aid}"
        secondary[aid] = f"D{aid}-b" if rng.random() < 0.25 else ""

    # benign cluster shared devices
    benign_devices: dict[str, list[str]] = {}
    for bc in benign_clusters:
        k = int(rng.integers(1, 3))
        devs = [f"DB{bc['cluster_id'][1:]}_{j}" for j in range(k)]
        benign_devices[bc["cluster_id"]] = devs
        for m in bc["members"]:
            primary[m] = devs[int(rng.integers(k))]

    # ring shared devices
    ring_devices: dict[str, list[str]] = {}
    for ring in rings:
        if ring["share_devices"]:
            k = int(rng.integers(2, 5))
            devs = [f"DR{ring['ring_id']}_{j}" for j in range(k)]
            ring_devices[ring["ring_id"]] = devs
            for m in ring["members"]:
                primary[m] = devs[int(rng.integers(k))]

    # ~3% of regular (non-benign) accounts share a device in pairs within cohort
    regular_by_cohort = {
        "early": [a for a in early_ids if role[a] == "regular" and a not in benign_of],
        "late": [a for a in late_ids if role[a] == "regular" and a not in benign_of],
    }
    shared_pairs = 0
    for coh, ids in regular_by_cohort.items():
        n_pairs = int(len(ids) * 0.03 / 2)
        picks = rng.choice(len(ids), size=2 * n_pairs, replace=False)
        for j in range(n_pairs):
            a, b = ids[int(picks[2 * j])], ids[int(picks[2 * j + 1])]
            dev = f"DS{coh[:1]}{j:03d}"
            primary[a] = primary[b] = dev
            shared_pairs += 1

    # ---------------- edges ----------------
    edges: list[dict] = []

    def add_edge(src, dst, ts_day, amount, channel, device, is_ring, ring_id):
        edges.append(
            {
                "src": src, "dst": dst, "amount_usd": round(float(amount), 2),
                "timestamp": (START + timedelta(days=float(ts_day))).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "ts_ms": int(START_MS + float(ts_day) * DAY_MS),
                "channel": channel, "device_id": device,
                "is_ring_edge": int(is_ring), "ring_id": ring_id,
            }
        )

    def dev_for(acct, rng_):
        sec = secondary.get(acct, "")
        if sec and rng_.random() < 0.20:
            return sec
        return primary[acct]

    def allowed(lo, hi):
        if hi <= lo:
            hi = lo + 0.01
        return lo, hi

    # ring internal edges
    for ring in rings:
        rid = ring["ring_id"]
        members = ring["members"]
        m = len(members)
        kind = ring["kind"]
        use_round = ring["use_round_amounts"]
        pairs: list[tuple[str, str, bool]] = []

        # Hamiltonian cycle
        for i in range(m):
            pairs.append((members[i], members[(i + 1) % m], False))
        # dense random internal edges (~2.5 per member, sparser now)
        n_rand = int(round(m * 2.5))
        for _ in range(n_rand):
            iu, iv = rng.choice(m, size=2, replace=False)
            pairs.append((members[int(iu)], members[int(iv)], False))
        # fan-in: 3 members send 2 edges each to a collector
        collector = members[int(rng.integers(m))]
        others = [x for x in members if x != collector]
        k = min(3, len(others))
        for u in rng.choice(len(others), size=k, replace=False):
            for _ in range(2):
                pairs.append((others[int(u)], collector, False))
        # fan-out: distributor sends 2 edges each to 3 members
        distributor = members[int(rng.integers(m))]
        others = [x for x in members if x != distributor]
        k = min(3, len(others))
        for v in rng.choice(len(others), size=k, replace=False):
            for _ in range(2):
                pairs.append((distributor, others[int(v)], False))
        # star burst into a hub (3-5 rapid edges from 3 members)
        hub = members[int(rng.integers(m))]
        others = [x for x in members if x != hub]
        k = min(3, len(others))
        for u in rng.choice(len(others), size=k, replace=False):
            for _ in range(int(rng.integers(3, 6))):
                pairs.append((others[int(u)], hub, True))
        # bridging rings: guarantee every late member links to an early member
        if kind == "bridging":
            early_m = ring["early_members"]
            for v in ring["late_members"]:
                pairs.append((v, early_m[int(rng.integers(len(early_m)))], False))

        for u, v, burst in pairs:
            cu, cv = cohort[u], cohort[v]
            if kind == "early_only":
                lo, hi = max(created[u], created[v]), min(active_end[u], active_end[v], SPLIT_DAY)
            elif kind == "late_only":
                lo, hi = max(created[u], created[v], SPLIT_DAY), min(active_end[u], active_end[v], HORIZON_DAYS)
            else:
                if cu == "early" and cv == "early":
                    lo, hi = max(created[u], created[v]), min(active_end[u], active_end[v], SPLIT_DAY)
                else:
                    lo, hi = max(created[u], created[v], SPLIT_DAY), min(active_end[u], active_end[v], HORIZON_DAYS)
            lo, hi = allowed(lo, hi)
            if burst:
                center = rng.uniform(lo, hi)
                ts_day = float(np.clip(center + rng.uniform(-0.02, 0.02), lo, hi))
            else:
                ts_day = rng.uniform(lo, hi)
            amount = (
                float(rng.choice(ROUND_AMOUNTS)) if use_round
                else float(np.clip(rng.lognormal(4.5, 1.0), 5, 50000))
            )
            add_edge(
                u, v, ts_day, amount, _pick(rng, RING_CHANNELS, RING_CHANNEL_P),
                dev_for(u, rng), 1, rid,
            )

    # benign cluster internal edges: dense, shared devices, random (non-round) amounts
    for bc in benign_clusters:
        members = bc["members"]
        m = len(members)
        coh = bc["cohort"]
        bpairs = [(members[i], members[(i + 1) % m]) for i in range(m)]
        for _ in range(int(round(m * 2.5))):
            iu, iv = rng.choice(m, size=2, replace=False)
            bpairs.append((members[int(iu)], members[int(iv)]))
        for u, v in bpairs:
            if coh == "early":
                lo, hi = max(created[u], created[v]), min(active_end[u], active_end[v], SPLIT_DAY)
            else:
                lo, hi = max(created[u], created[v], SPLIT_DAY), min(active_end[u], active_end[v], HORIZON_DAYS)
            lo, hi = allowed(lo, hi)
            ts_day = rng.uniform(lo, hi)
            amount = float(np.clip(rng.lognormal(4.0, 0.8), 5, 50000))
            add_edge(u, v, ts_day, amount, _pick(rng, RING_CHANNELS, RING_CHANNEL_P), dev_for(u, rng), 0, "")

    # background edges
    early_targets = early_ids
    late_targets = late_ids
    for acct in early_ids + late_ids:
        n_out = int(np.clip(rng.poisson(BACKGROUND_LAMBDA[role[acct]]), 1, 15))
        for _ in range(n_out):
            r = rng.random()
            if r < 0.40:
                ex = ex_ids[int(rng.integers(len(ex_ids)))]
                src, dst = (ex, acct) if rng.random() < 0.20 else (acct, ex)
            elif r < 0.54:
                mers = early_merchants if cohort[acct] == "early" else late_merchants
                m = mers[int(rng.integers(len(mers)))]
                src, dst = (m, acct) if rng.random() < 0.15 else (acct, m)
            else:
                if cohort[acct] == "early" and rng.random() < 0.15:
                    pool = late_targets
                else:
                    pool = early_targets if cohort[acct] == "early" else late_targets
                other = pool[int(rng.integers(len(pool)))]
                if other == acct:
                    other = pool[(pool.index(acct) + 1) % len(pool)]
                src, dst = acct, other
                if rng.random() < 0.20:
                    src, dst = dst, src
            # simultaneous activity window for the directed edge
            lo = max(created[src], created[dst])
            hi = min(active_end[src], active_end[dst], HORIZON_DAYS)
            if hi <= lo:
                continue
            ts_day = rng.uniform(lo, hi)
            amount = float(np.clip(rng.lognormal(4.3, 1.0), 5, 50000))
            add_edge(
                src, dst, ts_day, amount, _pick(rng, BG_CHANNELS, BG_CHANNEL_P),
                dev_for(src, rng), 0, "",
            )

    edges_df = pd.DataFrame(edges)
    edges_df.insert(0, "edge_id", [f"E{i + 1:06d}" for i in range(len(edges_df))])
    edges_df["timestamp"] = pd.to_datetime(edges_df["timestamp"], utc=True)
    edges_df = edges_df.sort_values(["ts_ms", "edge_id"]).reset_index(drop=True)

    acc_rows = []
    for aid in early_ids + late_ids + ex_ids:
        acc_rows.append(
            {
                "account_id": aid, "cohort": cohort[aid], "role": role[aid],
                "ring_id": ring_of.get(aid, ""), "label": label[aid],
                "created_day": round(created[aid], 3),
                "active_end_day": round(active_end[aid], 3),
                "kyc_tier": kyc[aid],
                "primary_device": primary[aid],
                "secondary_device": secondary[aid],
            }
        )
    acc_df = pd.DataFrame(acc_rows)
    acc_df = acc_df.sort_values("account_id").reset_index(drop=True)

    DATA.mkdir(exist_ok=True)
    acc_df.to_csv(DATA / "accounts.csv", index=False)
    edges_df.to_csv(DATA / "edges.csv", index=False)

    manifest = {
        "seed": SEED,
        "source": "synthetic",
        "timeline": {
            "start": START.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "horizon_days": HORIZON_DAYS,
            "split_day": SPLIT_DAY,
            "split_time": T_ISO,
            "note": "train edges ts < split_time; test edges ts >= split_time",
        },
        "nodes": {
            "total": len(acc_df),
            "early_targets": N_EARLY,
            "late_targets": N_LATE,
            "exchange_context": N_EXCHANGES,
            "roles": acc_df["role"].value_counts().to_dict(),
            "cohorts": acc_df["cohort"].value_counts().to_dict(),
        },
        "edges": {
            "total": int(len(edges_df)),
            "ring_edges": int(edges_df["is_ring_edge"].sum()),
            "background_edges": int((edges_df["is_ring_edge"] == 0).sum()),
            "pre_split": int((edges_df["ts_ms"] < START_MS + int(SPLIT_DAY * DAY_MS)).sum()),
            "post_split": int((edges_df["ts_ms"] >= START_MS + int(SPLIT_DAY * DAY_MS)).sum()),
        },
        "rings": [
            {
                "ring_id": r["ring_id"], "kind": r["kind"], "size": r["size"],
                "early_members": len(r["early_members"]),
                "late_members": len(r["late_members"]),
                "use_round_amounts": r["use_round_amounts"],
                "share_devices": r["share_devices"],
                "devices": ring_devices.get(r["ring_id"], []),
            }
            for r in rings
        ],
        "ring_members_total": int(acc_df["label"].sum()),
        "ring_members_early": int(((acc_df["label"] == 1) & (acc_df["cohort"] == "early")).sum()),
        "ring_members_late": int(((acc_df["label"] == 1) & (acc_df["cohort"] == "late")).sum()),
        "extended_early_context_accounts": len(extend_set),
        "bridging_early_members": len(bridge_early),
        "temporal_design_note": "early accounts live their full 7-14 day lifetime before the split, except bridging-ring early members and a random 20% context subset whose activity continues past the split; late accounts live 8-14 days after the split",
        "shared_device_pairs_regular": shared_pairs,
        "benign_clusters": {
            "count": len(benign_clusters),
            "members_early": sum(len(c["members"]) for c in benign_clusters if c["cohort"] == "early"),
            "members_late": sum(len(c["members"]) for c in benign_clusters if c["cohort"] == "late"),
            "clusters": [
                {"cluster_id": c["cluster_id"], "cohort": c["cohort"], "size": len(c["members"]),
                 "devices": benign_devices[c["cluster_id"]]}
                for c in benign_clusters
            ],
        },
        "benign_note": "benign dense clusters (label 0) share devices and transact densely but use random amounts and have no fan-in/fan-out/star-burst motifs",
        "background_lambda": BACKGROUND_LAMBDA,
        "background_mix": {
            "exchange": 0.40, "exchange_to_account_share": 0.20,
            "merchant": 0.14, "merchant_out_share": 0.15,
            "account_to_account": 0.46, "early_to_late_share": 0.15,
            "p2p_reverse_share": 0.20,
        },
        "ring_motifs": "Hamiltonian cycle + ~2.5 random internal edges per member + fan-in (3x2 to collector) + fan-out (distributor 2x3) + star burst (3 members x 3-5 edges into hub); bridging rings add one late->early edge per late member",
    }
    (DATA / "graph_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"accounts {len(acc_df)}, edges {len(edges_df)} "
          f"(ring {int(edges_df.is_ring_edge.sum())}, pre {manifest['edges']['pre_split']}, post {manifest['edges']['post_split']})")
    print("roles", manifest["nodes"]["roles"])
    print("rings", len(rings), "ring members", manifest["ring_members_total"],
          "early", manifest["ring_members_early"], "late", manifest["ring_members_late"])
    print("benign clusters", manifest["benign_clusters"]["count"],
          "early members", manifest["benign_clusters"]["members_early"],
          "late members", manifest["benign_clusters"]["members_late"])
    print("late roles", acc_df[acc_df.cohort == "late"]["role"].value_counts().to_dict())
    print("early roles", acc_df[acc_df.cohort == "early"]["role"].value_counts().to_dict())
    print("first edge:", edges_df.iloc[0].to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
