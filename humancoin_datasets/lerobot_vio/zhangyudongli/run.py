"""Run OpenVINS on Zhangyudongli HumanCOIN episodes with rectified stereo."""

from humancoin_datasets.lerobot_vio.L1.compute import plan_session
from humancoin_datasets.lerobot_vio.L1.run import main as run_vio


def plan_zhangyudongli(session, input_mode="rectified", zupt=False):
    if input_mode != "rectified":
        raise ValueError("Zhangyudongli VIO requires the exported rectified stereo streams")
    plans = plan_session(session, input_mode=input_mode, zupt=zupt,
                         imu_feature="observation.headband_imu", rectified_extrinsics=True)
    for plan in plans:
        root = plan["session"].parent / ".zhangyudongli_vio" / plan["session"].name
        plan["artifact_root"] = root
        plan["output"] = root / plan["output"].relative_to(plan["session"])
    return plans


def main(argv=None):
    return run_vio(argv, planner=plan_zhangyudongli, description=__doc__, default_init="dynamic-then-static")


if __name__ == "__main__":
    raise SystemExit(main())
