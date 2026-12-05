import math
from numbers import Real
import wandb

api = wandb.Api()

TARGET_ENTITY = "quadruped_capstone"
TARGET_PROJECT = "b1z1_as2piper_compare"

SOURCES = [
    ("quadruped_capstone/b1z1-low/auh8t2og", "b1z1"),
    ("quadruped_capstone/as2piper-low/as2piper_plate_C_orig_20261028_01", "as2piper"),
]

def resolve_run(path):
    try:
        return api.run(path)
    except Exception as exc:
        entity, project, name_or_id = path.split("/")
        print(f"Run ID 조회 실패, 표시 이름으로 검색: {name_or_id}")
        matches = [
            r for r in api.runs(f"{entity}/{project}")
            if r.name == name_or_id
        ]
        if len(matches) == 1:
            return matches[0]
        raise RuntimeError(
            f"Run을 찾지 못했거나 이름이 중복됨: {path}\n"
            "W&B의 entity/project/run_id를 확인하세요."
        ) from exc

# 원본 두 개가 모두 존재하는지 먼저 확인
resolved = []
for path, name in SOURCES:
    src = resolve_run(path)
    print(f"Found: {src.path} | name={src.name}")
    resolved.append((src, name))

# 새로운 프로젝트로 복제
for src, new_name in resolved:
    config = dict(src.config)
    config["copied_from"] = "/".join(src.path)

    with wandb.init(
        entity=TARGET_ENTITY,
        project=TARGET_PROJECT,
        name=new_name,
        group="comparison",
        config=config,
        tags=["copied"],
    ) as dst:

        count = 0
        for row in src.scan_history():
            step = row.get("_step")
            if step is None:
                continue

            metrics = {
                k: v
                for k, v in row.items()
                if not k.startswith("_")
                and isinstance(v, Real)
                and not isinstance(v, bool)
                and math.isfinite(float(v))
            }

            if metrics:
                dst.log(metrics, step=int(step))
                count += 1

        for k, v in dict(src.summary).items():
            if (
                not k.startswith("_")
                and isinstance(v, Real)
                and not isinstance(v, bool)
                and math.isfinite(float(v))
            ):
                dst.summary[k] = v

        print(f"Copied {new_name}: {count} history rows")
        print(f"New run URL: {dst.url}")

print("All done!")
