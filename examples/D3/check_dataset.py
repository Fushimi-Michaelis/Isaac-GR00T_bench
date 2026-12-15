"""Check a D3 export and decode one complete chunk using the official episode loader."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from examples.D3.d3_config import FPS, HORIZON, d3_config
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag


def check_dataset(dataset: Path, episode: int) -> None:
    meta = dataset / "meta"
    info = json.loads((meta / "info.json").read_text())
    if info["fps"] != FPS:
        raise ValueError(f"Expected {FPS} Hz, got {info['fps']}")
    for field in ("observation.state", "action"):
        feature = info["features"][field]
        if feature["shape"] != [55] or feature["dtype"] != "float32":
            raise ValueError(f"Expected {field} to contain 55 float32 values")
    schema = json.loads(Path(__file__).with_name("modality.json").read_text())
    recorded = json.loads((meta / "modality.json").read_text())
    if any(recorded.get(key) != value for key, value in schema.items()):
        raise ValueError("Dataset modality slices or camera/task keys differ from the D3 configuration")
    loader = LeRobotEpisodeLoader(dataset, d3_config)
    trajectory = loader.load_episode(episode, select_frames=lambda _: [0])
    if len(trajectory) < HORIZON:
        raise ValueError(f"Episode {episode} has only {len(trajectory)} frames")
    episode_id = loader.episodes_metadata[episode]["episode_index"]
    parquet = info["data_path"].format(episode_chunk=episode_id // info["chunks_size"], episode_index=episode_id)
    timestamps = pq.read_table(dataset / parquet, columns=["timestamp"])["timestamp"].to_numpy()
    np.testing.assert_allclose(np.diff(timestamps), 1 / FPS, atol=1e-4, rtol=0)
    step = extract_step_data(trajectory, 0, d3_config, EmbodimentTag.NEW_EMBODIMENT)
    for key, bounds in schema["action"].items():
        width = bounds["end"] - bounds["start"]
        for values, frames in ((step.states[key], 1), (step.actions[key], HORIZON)):
            if values.shape != (frames, width) or not np.isfinite(values).all():
                raise ValueError(f"Invalid {key} values, expected ({frames}, {width})")
    for key in schema["video"]:
        image = np.asarray(step.images[key][0])
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Invalid RGB image for {key}")
    if not isinstance(step.text, str) or not step.text.strip():
        raise ValueError("Missing episode instruction")
    print(f"Episode {episode}: {len(trajectory)} frames at {FPS} Hz, three RGB cameras, {HORIZON} x 55 targets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    check_dataset(args.dataset, args.episode)
