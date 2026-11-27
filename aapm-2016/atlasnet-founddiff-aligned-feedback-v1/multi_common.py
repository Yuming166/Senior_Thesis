"""Common frozen settings for the four-arm, multi-patient experiment."""
from shared_common import OUT, cohorts, read, save


EXP = OUT/"multi"
ARMS = ("multi_A", "multi_B", "multi_C", "multi_D", "multi_A_time")
OLD = ("founddiff", "fidelity_time", "response_300", "features_300")
STEPS = 320
CHECKPOINTS = (0, 80, 160, 320)
SEED = 26303


def folders():
    for name in ("results", "admin", "checkpoints", "clip", "logs"):
        (EXP/name).mkdir(parents=True, exist_ok=True)


def protocol():
    folders()
    groups = cohorts()
    config = dict(
        version=1, train=groups["train"], development=groups["validation"], locked=groups["test"],
        seed=SEED, updates=STEPS, checkpoints=CHECKPOINTS, warmup=10, arm=ARMS,
        weights={"R": .002, "K": .002},
        keep_goal="min(3.0, native FoundDiff pooled logit minus 0.35)",
        feedback_calls="one R or K scheduled sample per eight updates, alternating between R and K",
        sampling="2 R, 2 K, 2 other annotated metastases, 4 ordinary/edge/vessel-rich patches per ten updates; balanced by patient within each category",
        paired_fidelity="same source, geometry, patch order, optimizer and loss for all arms",
        mechanism="L160_3 previous direct response only; 32 mm hard in-plane support on three native planes",
        clip="old and new arm comparison, fixed default 26-connected native components, rank by peak native tumor logit",
        budget=[.5, 1.], wide=50)
    current = EXP/"admin/protocol.json"
    if current.exists():
        import json
        assert read(current) == json.loads(json.dumps(config))
    else:
        save(current, config)
    return config
