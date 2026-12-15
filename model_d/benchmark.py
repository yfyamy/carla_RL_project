"""Freeze the fresh empty-road starts without opening CARLA or scoring a policy."""

from pathlib import Path

from model_a.__main__ import digest, save_json
from model_a.evaluation import fixed_starts
from model_a.routes import build_catalog, load_opendrive_map


FINAL_TOWN = "Town06_Opt"
RESERVATION = Path("model_d/results/final_reservation.json")
XODR = Path("WindowsNoEditor/CarlaUE4/Content/Carla/Maps/OpenDrive") / f"{FINAL_TOWN}.xodr"


def start_manifest(catalog):
    plan = []
    for start in fixed_starts(catalog, "test", "straights"):
        plan.append({"route": start.route.id, "road_ids": list(start.route.road_ids),
                     "lane_ids": list(start.route.lane_ids), "station_m": round(start.route.start_s, 2),
                     "offset_m": start.offset, "yaw_deg": start.yaw})
    return plan


def reserve():
    if RESERVATION.exists():
        raise FileExistsError(f"Refusing to replace the reserved protocol at {RESERVATION}")
    catalog = build_catalog(load_opendrive_map(XODR, FINAL_TOWN), goal_distance_m=44.)
    plan = start_manifest(catalog)
    RESERVATION.parent.mkdir(parents=True, exist_ok=True)
    save_json(RESERVATION, {"town": FINAL_TOWN, "xodr_sha256": digest(XODR), "starts": plan,
                            "checkpoint_fractions": [.2, .4, .6, .8, 1.], "goal_distance_m": 44.,
                            "status": "reserved_before_model_d_scoring"})


if __name__ == "__main__":
    reserve()
