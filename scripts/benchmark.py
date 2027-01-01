"""Time GroovaMusic inside your running ComfyUI, with your own launch flags.

    python scripts/benchmark.py --url http://127.0.0.1:8188 --seconds 60

Times come from ComfyUI's own history, so they cover everything a click on Run costs. Loaded models are unloaded
first. A song may end before --seconds, so speed is audio length divided by run time. Standard library only.
"""

import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import threading
import time
import urllib.parse
import urllib.request

WORKFLOW = Path(__file__).resolve().parents[1] / "workflows" / "text_to_song-api.json"


def call(url, body=None):
    data = None if body is None else json.dumps(body).encode()
    with urllib.request.urlopen(urllib.request.Request(url, data, {"Content-Type": "application/json"}), timeout=30) as r:
        return r.read()


def run(url, graph):
    """(seconds, history entry) of one queued prompt."""
    prompt = json.loads(call(url + "/api/prompt", {"prompt": graph}))["prompt_id"]
    while prompt not in (history := json.loads(call(f"{url}/api/history/{prompt}"))):
        time.sleep(0.05)
    entry = history[prompt]
    events = {name: data for name, data in entry["status"]["messages"]}
    if entry["status"]["status_str"] != "success":
        raise SystemExit(f"run failed: {events.get('execution_error', entry['status'])}")
    return (events["execution_success"]["timestamp"] - events["execution_start"]["timestamp"]) / 1000, entry


def audio_seconds(url, entry):
    """Length of every song of a run, read from the FLAC headers."""
    lengths = []
    for item in (a for out in entry["outputs"].values() for a in out.get("audio", [])):
        head = call(f"{url}/api/view?{urllib.parse.urlencode({k: item[k] for k in ('filename', 'subfolder', 'type')})}")[:42]
        fields = int.from_bytes(head[18:26], "big")  # STREAMINFO: 20 bits sample rate, 8 bits layout, 36 bits sample count
        lengths.append((fields & (1 << 36) - 1) / (fields >> 44))
    return lengths


class PeakVRAM(threading.Thread):
    """Highest memory use of the whole card (desktop included), sampled by nvidia-smi."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stopped = 0, threading.Event()

    def run(self):
        while shutil.which("nvidia-smi") and not self.stopped.wait(0.1):
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
            self.peak = max([self.peak, *(int(v) for v in out.split() if v.isdigit())])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8188")
    p.add_argument("--model", default="groovamusic_int8_convrot.safetensors")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--sampler", default="multistep", choices=("multistep", "euler"))
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--json", help="write the results here")
    args = p.parse_args()
    graph = json.loads(WORKFLOW.read_text(encoding="utf-8"))
    nodes = {n["class_type"]: n["inputs"] for n in graph.values()}
    nodes["GroovaMusicLoader"]["model_name"] = args.model
    settings = nodes["GroovaMusicGenerate"]
    settings.update(max_seconds=args.seconds, batch_size=args.batch, sampler=args.sampler, steps=args.steps)
    for n in graph.values():  # temporary files only
        if n["class_type"] == "SaveAudio":
            n.update(class_type="PreviewAudio", inputs={"audio": n["inputs"]["audio"]})
    call(args.url + "/api/free", {"unload_models": True, "free_memory": True})
    time.sleep(1)
    vram, results = PeakVRAM(), []
    vram.start()
    first_seed = time.time_ns() % 2 ** 32
    for i in range(args.runs + 1):
        settings["seed"] = first_seed + 100 * i
        seconds, entry = run(args.url, graph)
        songs = audio_seconds(args.url, entry)
        results.append({"seconds": seconds, "songs": songs, "speed": sum(songs) / seconds})
        print(f"{'first run, loads the model' if i == 0 else f'run {i}':28s} {seconds:7.2f} s for {sum(songs):6.1f} s of audio   {results[-1]['speed']:.2f}x real time", flush=True)
    vram.stopped.set()
    print(f"median after the first run   {statistics.median(r['speed'] for r in results[1:]):.2f}x real time")
    print(f"peak memory on the card      {vram.peak} MiB" if vram.peak else "nvidia-smi not found: no memory figure")
    if args.json:
        Path(args.json).write_text(json.dumps(vars(args) | {"results": results, "card_peak_mib": vram.peak}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
