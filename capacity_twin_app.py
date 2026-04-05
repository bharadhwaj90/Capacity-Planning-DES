from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from statistics import mean
from typing import Dict, List, Optional
import math
import random

import matplotlib.pyplot as plt
import pandas as pd
import simpy
import streamlit as st


# -----------------------------
# Defaults
# -----------------------------


def default_bom_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"product": "GB200_RACK", "wafer": 1, "hbm": 2, "network": 1, "storage": 1},
            {"product": "HGX_CLUSTER", "wafer": 1, "hbm": 1, "network": 1, "storage": 1},
        ]
    )


def default_supply_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"resource": "wafer", "qty": 6, "planned_week": 2, "supplier": "Foundry_A"},
            {"resource": "hbm", "qty": 5, "planned_week": 3, "supplier": "HBM_A"},
            {"resource": "network", "qty": 5, "planned_week": 3, "supplier": "Net_A"},
            {"resource": "storage", "qty": 5, "planned_week": 4, "supplier": "Storage_A"},
            {"resource": "hbm", "qty": 4, "planned_week": 8, "supplier": "HBM_A"},
            {"resource": "wafer", "qty": 4, "planned_week": 9, "supplier": "Foundry_A"},
        ]
    )


def default_sites_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"customer": "Hyperscaler_A", "power_ready_week": 5, "cooling_ready_week": 5, "network_ready_week": 4},
            {"customer": "Hyperscaler_B", "power_ready_week": 8, "cooling_ready_week": 9, "network_ready_week": 7},
            {"customer": "NeoCloud_C", "power_ready_week": 6, "cooling_ready_week": 6, "network_ready_week": 6},
        ]
    )


def default_orders_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "order_id": "O1",
                "customer": "Hyperscaler_A",
                "product": "GB200_RACK",
                "qty": 1,
                "release_week": 1,
                "due_live_week": 7,
                "priority": 1,
                "value_per_unit": 20.0,
                "reallocatable": True,
                "max_hold_after_ship_weeks": 3,
            },
            {
                "order_id": "O2",
                "customer": "Hyperscaler_B",
                "product": "GB200_RACK",
                "qty": 1,
                "release_week": 1,
                "due_live_week": 8,
                "priority": 1,
                "value_per_unit": 22.0,
                "reallocatable": True,
                "max_hold_after_ship_weeks": 3,
            },
            {
                "order_id": "O3",
                "customer": "NeoCloud_C",
                "product": "HGX_CLUSTER",
                "qty": 1,
                "release_week": 2,
                "due_live_week": 7,
                "priority": 2,
                "value_per_unit": 12.0,
                "reallocatable": True,
                "max_hold_after_ship_weeks": 3,
            },
            {
                "order_id": "O4",
                "customer": "Hyperscaler_A",
                "product": "HGX_CLUSTER",
                "qty": 1,
                "release_week": 4,
                "due_live_week": 9,
                "priority": 1,
                "value_per_unit": 11.0,
                "reallocatable": True,
                "max_hold_after_ship_weeks": 2,
            },
            {
                "order_id": "O5",
                "customer": "Hyperscaler_B",
                "product": "HGX_CLUSTER",
                "qty": 1,
                "release_week": 5,
                "due_live_week": 11,
                "priority": 2,
                "value_per_unit": 11.0,
                "reallocatable": True,
                "max_hold_after_ship_weeks": 2,
            },
        ]
    )


def default_distribution_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"name": "supplier_delay_wafer", "description": "Delay applied to planned wafer receipt week before inventory is available.", "family": "triangular", "param1": 0.0, "param2": 1.0, "param3": 2.0},
            {"name": "supplier_delay_hbm", "description": "Delay applied to planned HBM receipt week before inventory is available.", "family": "triangular", "param1": 0.0, "param2": 1.0, "param3": 3.0},
            {"name": "supplier_delay_network", "description": "Delay applied to networking-component receipts before inventory is available.", "family": "triangular", "param1": 0.0, "param2": 0.5, "param3": 2.0},
            {"name": "supplier_delay_storage", "description": "Delay applied to storage-component receipts before inventory is available.", "family": "triangular", "param1": 0.0, "param2": 0.5, "param3": 2.0},
            {"name": "site_delay_power", "description": "Additional slip on top of the customer site's baseline power-ready week.", "family": "triangular", "param1": 0.0, "param2": 0.0, "param3": 3.0},
            {"name": "site_delay_cooling", "description": "Additional slip on top of the customer site's baseline cooling-ready week.", "family": "triangular", "param1": 0.0, "param2": 0.0, "param3": 3.0},
            {"name": "site_delay_network", "description": "Additional slip on top of the customer site's baseline network-ready week.", "family": "triangular", "param1": 0.0, "param2": 0.0, "param3": 2.0},
            {"name": "stage_time_cowos", "description": "Processing time for the CoWoS / advanced-packaging stage once a job starts.", "family": "triangular", "param1": 0.5, "param2": 1.0, "param3": 2.0},
            {"name": "stage_time_integration", "description": "Processing time for system integration / final assembly once a job starts.", "family": "triangular", "param1": 0.5, "param2": 1.25, "param3": 2.5},
            {"name": "stage_time_shipping", "description": "Transit time from shipment release until arrival at the customer site.", "family": "triangular", "param1": 0.2, "param2": 0.6, "param3": 1.5},
            {"name": "stage_time_install", "description": "Time an install crew spends bringing a shipped system to go-live.", "family": "triangular", "param1": 0.25, "param2": 0.75, "param3": 1.5},
        ]
    )


PROCESS_FLOW = [
    "Order release",
    "Backlog review",
    "Supplier receipts",
    "CoWoS / packaging",
    "Integration",
    "Shipment",
    "Site readiness gate",
    "Install crew",
    "Go live",
]


def init_session_state() -> None:
    defaults = {
        "bom_df": default_bom_df(),
        "supply_df": default_supply_df(),
        "sites_df": default_sites_df(),
        "orders_df": default_orders_df(),
        "distribution_df": default_distribution_df(),
        "horizon_weeks": 20,
        "cowos_lines": 2,
        "integration_bays": 2,
        "install_crews": 1,
        "init_wafer": 5,
        "init_hbm": 4,
        "init_network": 4,
        "init_storage": 4,
        "replications": 200,
        "seed": 42,
        "fill_reliability": 0.85,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value



def reset_defaults() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_session_state()


# -----------------------------
# Parsing helpers
# -----------------------------


def coerce_int(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype(int)
    return out



def coerce_float(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0.0).astype(float)
    return out


DISTRIBUTION_FAMILIES = ["deterministic", "uniform", "triangular", "normal", "lognormal", "exponential"]


def validate_distribution_row(row: pd.Series) -> Optional[str]:
    name = str(row.get("name", "")).strip()
    family = str(row.get("family", "")).strip().lower()
    p1 = float(row.get("param1", 0.0))
    p2 = float(row.get("param2", 0.0))
    p3 = float(row.get("param3", 0.0))
    if not name:
        return "Distribution row is missing a name."
    if family not in DISTRIBUTION_FAMILIES:
        return f"{name}: unsupported family '{family}'."
    if family == "uniform" and p2 < p1:
        return f"{name}: uniform requires param2 >= param1."
    if family == "triangular" and not (p1 <= p2 <= p3):
        return f"{name}: triangular requires param1 <= param2 <= param3."
    if family in {"normal", "lognormal"} and p2 < 0:
        return f"{name}: normal/lognormal require param2 >= 0."
    if family == "exponential" and p1 <= 0:
        return f"{name}: exponential requires param1 > 0."
    return None



def prepare_inputs() -> dict:
    bom_df = st.session_state.bom_df.copy()
    supply_df = st.session_state.supply_df.copy()
    sites_df = st.session_state.sites_df.copy()
    orders_df = st.session_state.orders_df.copy()
    dist_df = st.session_state.distribution_df.copy()

    bom_df = coerce_int(bom_df, ["wafer", "hbm", "network", "storage"])
    supply_df = coerce_int(supply_df, ["qty", "planned_week"])
    sites_df = coerce_int(sites_df, ["power_ready_week", "cooling_ready_week", "network_ready_week"])
    orders_df = coerce_int(orders_df, ["qty", "release_week", "due_live_week", "priority", "max_hold_after_ship_weeks"])
    orders_df = coerce_float(orders_df, ["value_per_unit"])
    dist_df = coerce_float(dist_df, ["param1", "param2", "param3"])

    bom_df = bom_df.dropna(subset=["product"])
    supply_df = supply_df.dropna(subset=["resource"])
    sites_df = sites_df.dropna(subset=["customer"])
    orders_df = orders_df.dropna(subset=["order_id", "customer", "product"])
    dist_df = dist_df.dropna(subset=["name", "family"])

    bom_df["product"] = bom_df["product"].astype(str)
    supply_df["resource"] = supply_df["resource"].astype(str)
    supply_df["supplier"] = supply_df.get("supplier", "").astype(str)
    sites_df["customer"] = sites_df["customer"].astype(str)
    orders_df["order_id"] = orders_df["order_id"].astype(str)
    orders_df["customer"] = orders_df["customer"].astype(str)
    orders_df["product"] = orders_df["product"].astype(str)
    if "reallocatable" not in orders_df.columns:
        orders_df["reallocatable"] = True
    orders_df["reallocatable"] = orders_df["reallocatable"].fillna(True).astype(bool)
    dist_df["name"] = dist_df["name"].astype(str)
    dist_df["family"] = dist_df["family"].astype(str).str.lower()

    errors = []
    for _, row in dist_df.iterrows():
        msg = validate_distribution_row(row)
        if msg:
            errors.append(msg)
    if errors:
        raise ValueError("\n".join(errors))

    bom = {}
    for _, row in bom_df.iterrows():
        bom[row["product"]] = {
            "wafer": int(row.get("wafer", 0)),
            "hbm": int(row.get("hbm", 0)),
            "network": int(row.get("network", 0)),
            "storage": int(row.get("storage", 0)),
        }

    distributions = {}
    for _, row in dist_df.iterrows():
        distributions[row["name"]] = {
            "family": row["family"],
            "param1": float(row.get("param1", 0.0)),
            "param2": float(row.get("param2", 0.0)),
            "param3": float(row.get("param3", 0.0)),
        }

    return {
        "horizon_weeks": int(st.session_state.horizon_weeks),
        "cowos_lines": int(st.session_state.cowos_lines),
        "integration_bays": int(st.session_state.integration_bays),
        "install_crews": int(st.session_state.install_crews),
        "initial_inventory": {
            "wafer": int(st.session_state.init_wafer),
            "hbm": int(st.session_state.init_hbm),
            "network": int(st.session_state.init_network),
            "storage": int(st.session_state.init_storage),
        },
        "replications": int(st.session_state.replications),
        "seed": int(st.session_state.seed),
        "fill_reliability": float(st.session_state.fill_reliability),
        "bom": bom,
        "bom_df": bom_df,
        "supply_df": supply_df,
        "sites_df": sites_df,
        "orders_df": orders_df,
        "distribution_df": dist_df,
        "distributions": distributions,
    }


# -----------------------------
# DES engine
# -----------------------------


class CapacityTwinModel:
    def __init__(self, config: dict, seed: int = 1):
        self.cfg = deepcopy(config)
        self.rng = random.Random(seed)
        self.env = simpy.Environment()

        self.cowos = simpy.PriorityResource(self.env, capacity=self.cfg["cowos_lines"])
        self.integration = simpy.PriorityResource(self.env, capacity=self.cfg["integration_bays"])
        self.install = simpy.PriorityResource(self.env, capacity=self.cfg["install_crews"])

        self.inventory = defaultdict(int)
        self.inventory.update(self.cfg["initial_inventory"])

        self.backlog: List[dict] = []
        self.in_process: List[dict] = []
        self.shipped_waiting_site: List[dict] = []
        self.completed: List[dict] = []

        self.event_log: List[dict] = []
        self.weekly_snapshots: List[dict] = []
        self.busy_time = defaultdict(float)
        self.sites = self._initialize_sites(self.cfg["sites_df"])

        self.env.process(self.release_orders())
        self.env.process(self.weekly_sop_review())
        self.env.process(self.monitor())

        for _, commit in self.cfg["supply_df"].iterrows():
            self.env.process(self.supplier_arrival(commit.to_dict()))

    def _draw_distribution(self, name: str) -> float:
        spec = self.cfg["distributions"].get(name)
        if not spec:
            return 0.0
        family = spec["family"]
        p1 = float(spec.get("param1", 0.0))
        p2 = float(spec.get("param2", 0.0))
        p3 = float(spec.get("param3", 0.0))
        if family == "deterministic":
            value = p1
        elif family == "uniform":
            value = self.rng.uniform(p1, p2)
        elif family == "triangular":
            value = self.rng.triangular(p1, p3, p2)
        elif family == "normal":
            value = self.rng.gauss(p1, p2)
        elif family == "lognormal":
            value = self.rng.lognormvariate(p1, p2)
        elif family == "exponential":
            value = self.rng.expovariate(1.0 / p1)
        else:
            value = 0.0
        return max(0.0, value)

    def _initialize_sites(self, sites_df: pd.DataFrame) -> Dict[str, tuple]:
        sites = {}
        for _, row in sites_df.iterrows():
            power = int(row["power_ready_week"]) + int(round(self._draw_distribution("site_delay_power")))
            cooling = int(row["cooling_ready_week"]) + int(round(self._draw_distribution("site_delay_cooling")))
            network = int(row["network_ready_week"]) + int(round(self._draw_distribution("site_delay_network")))
            sites[str(row["customer"])] = (power, cooling, network)
        return sites

    def sample_supplier_delay(self, resource: str) -> int:
        return int(round(self._draw_distribution(f"supplier_delay_{resource}")))

    def sample_fill_rate(self, resource: str) -> float:
        reliability = min(max(float(self.cfg["fill_reliability"]), 0.5), 0.99)
        u = self.rng.random()
        full_cut = reliability
        partial_cut = min(0.99, reliability + 0.12)
        if u < full_cut:
            return 1.0
        if u < partial_cut:
            return 0.9
        return 0.75

    def sample_stage_time(self, stage: str, qty: int) -> float:
        base = self._draw_distribution(f"stage_time_{stage}")
        return base * qty

    def log(self, event_type: str, **kwargs) -> None:
        row = {"time": round(self.env.now, 3), "event": event_type}
        row.update(kwargs)
        self.event_log.append(row)

    def site_ready_week(self, customer: str) -> int:
        power, cooling, network = self.sites[customer]
        return max(power, cooling, network)

    def can_start_build(self, order: dict) -> bool:
        req = self.cfg["bom"][order["product"]]
        return all(self.inventory[r] >= int(q) * int(order["qty"]) for r, q in req.items())

    def consume_bom(self, order: dict) -> None:
        req = self.cfg["bom"][order["product"]]
        for r, q in req.items():
            self.inventory[r] -= int(q) * int(order["qty"])

    def candidate_sort_key(self, order: dict):
        return (int(order["priority"]), int(order["due_live_week"]), -float(order["value_per_unit"]))

    def dispatch_backlog(self) -> None:
        candidates = sorted(
            [o for o in self.backlog if o["status"] == "backlog"],
            key=self.candidate_sort_key,
        )
        for order in list(candidates):
            if order["product"] not in self.cfg["bom"]:
                continue
            if self.can_start_build(order):
                self.consume_bom(order)
                self.backlog.remove(order)
                order["status"] = "in_process"
                order["started_week"] = self.env.now
                order["allocated_week"] = self.env.now
                order["site_ready_week"] = self.site_ready_week(order["customer"])
                self.in_process.append(order)
                self.log(
                    "order_dispatched",
                    order_id=order["order_id"],
                    customer=order["customer"],
                    product=order["product"],
                    qty=order["qty"],
                    site_ready_week=order["site_ready_week"],
                )
                self.env.process(self.build_ship_install(order))

    def release_orders(self):
        records = self.cfg["orders_df"].to_dict("records")
        orders = sorted(records, key=lambda o: int(o["release_week"]))
        for order in orders:
            if int(order["release_week"]) > self.env.now:
                yield self.env.timeout(int(order["release_week"]) - self.env.now)
            order = dict(order)
            order.update(
                {
                    "status": "backlog",
                    "started_week": None,
                    "packaged_week": None,
                    "integrated_week": None,
                    "shipped_week": None,
                    "live_week": None,
                    "allocated_week": None,
                    "reallocated_from": None,
                    "site_ready_week": None,
                }
            )
            self.backlog.append(order)
            self.log(
                "order_released",
                order_id=order["order_id"],
                customer=order["customer"],
                product=order["product"],
                qty=order["qty"],
                due_live_week=order["due_live_week"],
            )

    def supplier_arrival(self, commit: dict):
        planned_week = int(commit["planned_week"])
        resource = str(commit["resource"])
        actual_week = planned_week + self.sample_supplier_delay(resource)
        if actual_week > self.env.now:
            yield self.env.timeout(actual_week - self.env.now)
        fill = self.sample_fill_rate(resource)
        received = int(round(int(commit["qty"]) * fill))
        self.inventory[resource] += received
        self.log(
            "supplier_arrival",
            resource=resource,
            supplier=str(commit.get("supplier", "")),
            planned_qty=int(commit["qty"]),
            received_qty=received,
            planned_week=planned_week,
            actual_week=actual_week,
        )

    def build_ship_install(self, order: dict):
        with self.cowos.request(priority=int(order["priority"])) as req:
            yield req
            start = self.env.now
            dur = self.sample_stage_time("cowos", int(order["qty"]))
            yield self.env.timeout(dur)
            self.busy_time["cowos"] += self.env.now - start
            order["packaged_week"] = self.env.now
            self.log("cowos_complete", order_id=order["order_id"])

        with self.integration.request(priority=int(order["priority"])) as req:
            yield req
            start = self.env.now
            dur = self.sample_stage_time("integration", int(order["qty"]))
            yield self.env.timeout(dur)
            self.busy_time["integration"] += self.env.now - start
            order["integrated_week"] = self.env.now
            self.log("integration_complete", order_id=order["order_id"])

        yield self.env.timeout(self.sample_stage_time("shipping", int(order["qty"])))
        order["shipped_week"] = self.env.now
        order["status"] = "shipped"
        self.log("shipment_arrived_customer_site", order_id=order["order_id"], customer=order["customer"])

        site_week = self.site_ready_week(order["customer"])
        if self.env.now < site_week:
            hold_time = site_week - self.env.now
            if hold_time > int(order["max_hold_after_ship_weeks"]) and bool(order.get("reallocatable", True)):
                target = self.find_reallocation_target(order)
                if target:
                    original_customer = order["customer"]
                    order["customer"] = target
                    order["reallocated_from"] = original_customer
                    site_week = self.site_ready_week(target)
                    self.log(
                        "order_reallocated_after_ship",
                        order_id=order["order_id"],
                        from_customer=original_customer,
                        to_customer=target,
                    )
            if self.env.now < site_week:
                self.shipped_waiting_site.append(order)
                yield self.env.timeout(site_week - self.env.now)
                if order in self.shipped_waiting_site:
                    self.shipped_waiting_site.remove(order)

        with self.install.request(priority=int(order["priority"])) as req:
            yield req
            start = self.env.now
            dur = self.sample_stage_time("install", int(order["qty"]))
            yield self.env.timeout(dur)
            self.busy_time["install"] += self.env.now - start

        order["live_week"] = self.env.now
        order["status"] = "live"
        self.completed.append(order)
        if order in self.in_process:
            self.in_process.remove(order)
        self.log(
            "go_live",
            order_id=order["order_id"],
            customer=order["customer"],
            reallocated_from=order["reallocated_from"],
            due_live_week=order["due_live_week"],
            live_week=order["live_week"],
        )

    def weekly_sop_review(self):
        while True:
            self.dispatch_backlog()
            yield self.env.timeout(1.0)

    def monitor(self):
        while True:
            self.weekly_snapshots.append(
                {
                    "week": round(self.env.now, 2),
                    "backlog_orders": len(self.backlog),
                    "in_process_orders": len(self.in_process),
                    "waiting_site_orders": len(self.shipped_waiting_site),
                    "cowos_q": len(self.cowos.queue),
                    "integration_q": len(self.integration.queue),
                    "install_q": len(self.install.queue),
                    "wafer_inv": self.inventory["wafer"],
                    "hbm_inv": self.inventory["hbm"],
                    "network_inv": self.inventory["network"],
                    "storage_inv": self.inventory["storage"],
                }
            )
            yield self.env.timeout(1.0)

    def find_reallocation_target(self, order: dict) -> Optional[str]:
        current = order["customer"]
        candidates = []
        for cust, readiness in self.sites.items():
            if cust == current:
                continue
            candidates.append((max(readiness), cust))
        candidates.sort()
        return candidates[0][1] if candidates else None

    def order_outcomes_df(self) -> pd.DataFrame:
        records = self.backlog + self.in_process + self.shipped_waiting_site + self.completed
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records)
        df = df.drop_duplicates(subset=["order_id"], keep="last")
        return df.sort_values(["due_live_week", "priority", "order_id"]).reset_index(drop=True)

    def summary(self) -> Dict[str, float]:
        orders_df = self.order_outcomes_df()
        if orders_df.empty:
            return {
                "orders_total": 0,
                "orders_completed": 0,
                "orders_incomplete": 0,
                "on_time_live_rate": 0.0,
                "avg_lateness_weeks": 0.0,
                "revenue_live": 0.0,
                "revenue_not_live": 0.0,
                "cowos_util": 0.0,
                "integration_util": 0.0,
                "install_util": 0.0,
                "reallocated_orders": 0,
                "ending_backlog_orders": 0,
                "ending_waiting_site_orders": 0,
            }
        completed = orders_df[orders_df["live_week"].notna()].copy()
        incomplete = orders_df[orders_df["live_week"].isna()].copy()
        if not completed.empty:
            completed["lateness"] = (completed["live_week"] - completed["due_live_week"]).clip(lower=0)
            on_time_rate = float((completed["live_week"] <= completed["due_live_week"]).mean())
            avg_lateness = float(completed["lateness"].mean())
        else:
            on_time_rate = 0.0
            avg_lateness = 0.0

        horizon = max(1, int(self.cfg["horizon_weeks"]))
        cowos_util = self.busy_time["cowos"] / max(1e-9, self.cfg["cowos_lines"] * horizon)
        integration_util = self.busy_time["integration"] / max(1e-9, self.cfg["integration_bays"] * horizon)
        install_util = self.busy_time["install"] / max(1e-9, self.cfg["install_crews"] * horizon)

        return {
            "orders_total": int(len(orders_df)),
            "orders_completed": int(len(completed)),
            "orders_incomplete": int(len(incomplete)),
            "on_time_live_rate": on_time_rate,
            "avg_lateness_weeks": avg_lateness,
            "revenue_live": float((completed["qty"] * completed["value_per_unit"]).sum()) if not completed.empty else 0.0,
            "revenue_not_live": float((incomplete["qty"] * incomplete["value_per_unit"]).sum()) if not incomplete.empty else 0.0,
            "cowos_util": float(cowos_util),
            "integration_util": float(integration_util),
            "install_util": float(install_util),
            "reallocated_orders": int(completed["reallocated_from"].notna().sum()) if "reallocated_from" in completed.columns else 0,
            "ending_backlog_orders": int((orders_df["status"] == "backlog").sum()),
            "ending_waiting_site_orders": int((orders_df["status"] == "shipped").sum()),
        }



def run_one(config: dict, seed: int) -> dict:
    model = CapacityTwinModel(config, seed=seed)
    model.env.run(until=config["horizon_weeks"])
    return {
        "summary": model.summary(),
        "events": pd.DataFrame(model.event_log),
        "snapshots": pd.DataFrame(model.weekly_snapshots),
        "orders": model.order_outcomes_df(),
    }



def run_replications(config: dict, n: int, seed0: int) -> pd.DataFrame:
    rows = []
    for i in range(n):
        model = CapacityTwinModel(config, seed=seed0 + i)
        model.env.run(until=config["horizon_weeks"])
        summary = model.summary()
        summary["replication"] = i + 1
        rows.append(summary)
    return pd.DataFrame(rows)


# -----------------------------
# Plot helpers
# -----------------------------


def plot_histogram(df: pd.DataFrame, column: str, title: str):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df[column].dropna(), bins=20)
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("count")
    fig.tight_layout()
    return fig



def plot_bar(summary: dict):
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ["CoWoS", "Integration", "Install"]
    vals = [summary["cowos_util"], summary["integration_util"], summary["install_util"]]
    ax.bar(labels, vals)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("utilization")
    ax.set_title("Single-run bottleneck utilization")
    fig.tight_layout()
    return fig


def process_flow_html() -> str:
    colors = {
        "default": "#f8fafc",
        "internal": "#fde68a",
        "gate": "#bfdbfe",
        "final": "#bbf7d0",
    }
    cards = []
    for idx, step in enumerate(PROCESS_FLOW, start=1):
        if step in {"CoWoS / packaging", "Integration", "Install crew"}:
            bg = colors["internal"]
            accent = "#92400e"
        elif step == "Site readiness gate":
            bg = colors["gate"]
            accent = "#1d4ed8"
        elif step == "Go live":
            bg = colors["final"]
            accent = "#166534"
        else:
            bg = colors["default"]
            accent = "#334155"
        cards.append(
            "<div style='display:flex;align-items:flex-start;gap:12px;margin:10px 0;'>"
            f"<div style='min-width:38px;height:38px;border-radius:999px;background:#0f172a;color:#ffffff;display:flex;align-items:center;justify-content:center;font-size:15px;font-weight:700;box-shadow:0 1px 3px rgba(0,0,0,0.18);'>{idx}</div>"
            f"<div style='flex:1;padding:14px 16px;border-radius:14px;background:{bg};border-left:6px solid {accent};border:1px solid #cbd5e1;color:#0f172a;font-size:18px;font-weight:700;line-height:1.35;box-shadow:0 1px 3px rgba(15,23,42,0.08);'>{step}</div>"
            "</div>"
            + ("<div style='margin:-2px 0 2px 18px;padding:0;color:#475569;font-size:28px;font-weight:700;line-height:1;'>↓</div>" if idx < len(PROCESS_FLOW) else "")
        )
    return "<div style='max-width:840px;margin-top:8px'>" + "".join(cards) + "</div>"


# -----------------------------
# UI
# -----------------------------


st.set_page_config(page_title="Digital Twin - Capacity modeling", layout="wide")
init_session_state()

st.title("Digital Twin - Capacity modeling")
st.caption(
    "Edit assumptions, orders, supplier commits, customer readiness, and stochastic distributions. "
    "Run a single experiment plus Monte Carlo replications to validate a plan under uncertainty."
)

with st.sidebar:
    st.header("Controls")
    st.number_input("Horizon (weeks)", min_value=4, max_value=104, key="horizon_weeks")
    st.number_input("CoWoS lines", min_value=1, max_value=20, key="cowos_lines")
    st.number_input("Integration bays", min_value=1, max_value=20, key="integration_bays")
    st.number_input("Install crews", min_value=1, max_value=20, key="install_crews")
    st.divider()
    st.subheader("Initial inventory")
    st.number_input("Initial wafer", min_value=0, max_value=1000, key="init_wafer")
    st.number_input("Initial HBM", min_value=0, max_value=1000, key="init_hbm")
    st.number_input("Initial network", min_value=0, max_value=1000, key="init_network")
    st.number_input("Initial storage", min_value=0, max_value=1000, key="init_storage")
    st.divider()
    st.subheader("Other uncertainty")
    st.slider("Fill reliability", min_value=0.50, max_value=0.99, step=0.01, key="fill_reliability")
    st.divider()
    st.number_input("Replications", min_value=1, max_value=5000, key="replications")
    st.number_input("Base seed", min_value=1, max_value=10_000_000, key="seed")
    run_clicked = st.button("Run experiment", type="primary", use_container_width=True)
    if st.button("Reset example data", use_container_width=True):
        reset_defaults()
        st.rerun()

readme_tab, input_tab, results_tab = st.tabs(["README", "Inputs", "Results"])

with readme_tab:
    st.subheader("What this model is")
    st.markdown(
        "This app is a discrete-event simulation that validates a weekly capacity plan under uncertainty. "
        "It does **not** optimize the plan by itself. Instead, it takes the plan and assumptions you enter, "
        "simulates supplier delays, queueing at constrained resources, site-readiness slippage, and install delays, "
        "then shows whether orders still go live on time."
    )

    st.subheader("Visual process flow")
    st.markdown(process_flow_html(), unsafe_allow_html=True)
    st.caption("Orange = internal bottlenecks, blue = customer readiness gate, green = final outcome. All delay and process-time inputs in this app are in weeks unless explicitly noted otherwise.")

    st.subheader("Inputs you can change")
    st.markdown(
        "**Controls** let you change horizon, CoWoS lines, integration bays, install crews, initial inventory, "
        "replications, seed, and fill reliability.\n\n"
        "**BOM by product** defines how many wafer, HBM, network, and storage units each product consumes.\n\n"
        "**Supplier commits** define inbound supply by resource and planned week.\n\n"
        "**Customer site readiness** defines the baseline weeks when power, cooling, and network will be ready.\n\n"
        "**Orders / allocations to validate** define the demand lines you want to stress-test: customer, product, quantity, priority, release week, due week, value, and whether reallocation is allowed.\n\n"
        "**Stochastic distributions** let you change the statistical distribution used for each delay or stage time, and the table now includes a plain-English description of what each row controls. All timing values are in weeks."
    )

    st.subheader("How to simulate scenarios")
    st.markdown(
        "Examples:\n"
        "- Make HBM less reliable by delaying `supplier_delay_hbm` or lowering `Fill reliability`.\n"
        "- Make customer deployment harder by increasing `site_delay_power`, `site_delay_cooling`, or `site_delay_network`.\n"
        "- Create a packaging bottleneck by increasing `stage_time_cowos` or reducing `CoWoS lines`.\n"
        "- Test a field deployment bottleneck by increasing `stage_time_install` or reducing `Install crews`."
    )

    st.subheader("How to read the output")
    st.markdown(
        "**Orders completed** tells you how many orders actually reached go-live by the end of the horizon.\n\n"
        "**On-time live rate** is the share of completed orders whose live week was on or before the due week.\n\n"
        "**Avg lateness (weeks)** shows lateness for completed orders only, clipped at zero.\n\n"
        "**Live revenue** is the value of completed orders; **revenue not live** is value still stranded at horizon end.\n\n"
        "**Flow charts** show where work accumulates over time: backlog, in process, or waiting at the customer site.\n\n"
        "**Inventory charts** show whether shortages are driven by wafer, HBM, network, or storage.\n\n"
        "**Bottleneck utilization** helps identify whether CoWoS, integration, or install is governing the plan.\n\n"
        "**Replication distributions** show how robust the plan is across many random draws, not just one run.\n\n"
        "**Order outcomes** show the path of each order through the simulation.\n\n"
        "**Event log** shows every major event in time order so you can trace exactly why a plan succeeded or failed."
    )

    st.subheader("Distribution parameters")
    st.markdown(
        "Use these families in the stochastic table:\n\n"
        "- `deterministic`: `param1 = value`\n"
        "- `uniform`: `param1 = low`, `param2 = high`\n"
        "- `triangular`: `param1 = low`, `param2 = mode`, `param3 = high`\n"
        "- `normal`: `param1 = mean`, `param2 = std dev`\n"
        "- `lognormal`: `param1 = mu`, `param2 = sigma`\n"
        "- `exponential`: `param1 = mean`\n\n"
        "For all delay and stage-time distributions, the numeric values are in **weeks**."
    )

with input_tab:
    st.subheader("Edit model tables")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**BOM by product**")
        bom_df = st.data_editor(
            st.session_state.bom_df,
            num_rows="dynamic",
            use_container_width=True,
            key="bom_editor",
        )
        st.session_state.bom_df = bom_df
    with c2:
        st.markdown("**Supplier commits**")
        supply_df = st.data_editor(
            st.session_state.supply_df,
            num_rows="dynamic",
            use_container_width=True,
            key="supply_editor",
        )
        st.session_state.supply_df = supply_df

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Customer site readiness**")
        sites_df = st.data_editor(
            st.session_state.sites_df,
            num_rows="dynamic",
            use_container_width=True,
            key="sites_editor",
        )
        st.session_state.sites_df = sites_df
    with c4:
        st.markdown("**Orders / allocations to validate**")
        orders_df = st.data_editor(
            st.session_state.orders_df,
            num_rows="dynamic",
            use_container_width=True,
            key="orders_editor",
        )
        st.session_state.orders_df = orders_df

    st.markdown("**Stochastic distributions**")
    st.caption("Each row defines the distribution the simulation samples from for a specific delay or stage time. Units for delays and durations are **weeks**.")
    dist_df = st.data_editor(
        st.session_state.distribution_df,
        num_rows="dynamic",
        use_container_width=True,
        key="distribution_editor",
        column_config={
            "description": st.column_config.TextColumn(
                "What this delay means",
                help="Plain-English description of where this delay or duration is used in the simulation.",
                disabled=True,
                width="large",
            ),
            "family": st.column_config.SelectboxColumn(options=DISTRIBUTION_FAMILIES),
            "param1": st.column_config.NumberColumn(help="Units are weeks."),
            "param2": st.column_config.NumberColumn(help="Units are weeks where applicable."),
            "param3": st.column_config.NumberColumn(help="Units are weeks where applicable."),
        },
    )
    st.session_state.distribution_df = dist_df

with results_tab:
    if run_clicked:
        try:
            cfg = prepare_inputs()
            with st.spinner("Running single simulation and replications..."):
                single = run_one(cfg, seed=cfg["seed"])
                reps = run_replications(cfg, n=cfg["replications"], seed0=cfg["seed"])
            st.session_state["last_result"] = {"single": single, "reps": reps, "cfg": cfg}
        except Exception as e:
            st.error(str(e))

    result = st.session_state.get("last_result")
    if not result:
        st.info("Set inputs, then click **Run experiment** in the sidebar.")
    else:
        single = result["single"]
        reps = result["reps"]
        summary = single["summary"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Orders completed", f"{summary['orders_completed']}/{summary['orders_total']}")
        m2.metric("On-time live rate", f"{summary['on_time_live_rate']:.1%}")
        m3.metric("Avg lateness (weeks)", f"{summary['avg_lateness_weeks']:.2f}")
        m4.metric("Live revenue", f"{summary['revenue_live']:.1f}")

        m5, m6, m7, m8 = st.columns(4)
        m5.metric("End backlog orders", f"{summary['ending_backlog_orders']}")
        m6.metric("Waiting-site orders", f"{summary['ending_waiting_site_orders']}")
        m7.metric("Mean repl. on-time", f"{reps['on_time_live_rate'].mean():.1%}")
        m8.metric("Mean repl. late weeks", f"{reps['avg_lateness_weeks'].mean():.2f}")

        t1, t2, t3, t4 = st.tabs(["Flow charts", "Replication distributions", "Order outcomes", "Event log"])

        with t1:
            snapshots = single["snapshots"]
            if not snapshots.empty:
                st.markdown("**Order flow over time**")
                st.line_chart(snapshots.set_index("week")[["backlog_orders", "in_process_orders", "waiting_site_orders"]])
                st.markdown("**Inventory over time**")
                st.line_chart(snapshots.set_index("week")[["wafer_inv", "hbm_inv", "network_inv", "storage_inv"]])
                st.pyplot(plot_bar(summary))
            else:
                st.warning("No snapshot data available.")

        with t2:
            c1, c2 = st.columns(2)
            with c1:
                st.pyplot(plot_histogram(reps, "on_time_live_rate", "Replication on-time live rate"))
            with c2:
                st.pyplot(plot_histogram(reps, "avg_lateness_weeks", "Replication average lateness"))
            st.dataframe(reps, use_container_width=True)
            st.download_button(
                "Download replication summary CSV",
                data=reps.to_csv(index=False),
                file_name="replication_summary.csv",
                mime="text/csv",
            )

        with t3:
            orders = single["orders"]
            if not orders.empty:
                display_cols = [
                    "order_id", "customer", "product", "qty", "priority", "status",
                    "release_week", "due_live_week", "allocated_week", "started_week",
                    "packaged_week", "integrated_week", "shipped_week", "live_week",
                    "site_ready_week", "reallocated_from", "value_per_unit",
                ]
                display_cols = [c for c in display_cols if c in orders.columns]
                st.dataframe(orders[display_cols], use_container_width=True)
                st.download_button(
                    "Download order outcomes CSV",
                    data=orders.to_csv(index=False),
                    file_name="order_outcomes.csv",
                    mime="text/csv",
                )
            else:
                st.warning("No order outcomes available.")

        with t4:
            events = single["events"]
            if not events.empty:
                st.dataframe(events, use_container_width=True, height=500)
                st.download_button(
                    "Download event log CSV",
                    data=events.to_csv(index=False),
                    file_name="event_log.csv",
                    mime="text/csv",
                )
            else:
                st.warning("No event log available.")
