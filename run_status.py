"""Machine-readable status and events for Studio and command-line training."""

import json
import os
import time


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    for attempt in range(5):
        try:
            pending.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.02)


class RunStatus:
    def __init__(self, folder, emit):
        self.folder = folder
        self.emit = emit
        self.state = dict(run_id=folder.name, run_dir=str(folder), pid=os.getpid(),
                          state="starting", steps=0, target=None)
        self("status", text="Starting training worker")

    def __call__(self, kind, **fields):
        now = time.time()
        event_fields = fields
        if kind == "workers":
            event_fields = {**fields, "rows": [{key: value for key, value in row.items() if key != "image"}
                                               for row in fields["rows"]]}
        with (self.folder / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(kind=kind, time=now, **event_fields), allow_nan=False) + "\n")
        if kind == "status":
            self.state["phase"] = fields["text"]
            if fields["text"] == "Training":
                self.state["state"] = "running"
            elif fields["text"] == "Paused":
                self.state["state"] = "paused"
            elif fields["text"].startswith("Evaluating"):
                self.state["state"] = "evaluating"
        elif kind == "progress":
            self.state.update(fields)
        elif kind in {"configured", "evaluation", "training_metrics", "early_stop", "best", "workers"}:
            self.state[kind] = event_fields
        elif kind == "saved":
            self.state["last_checkpoint"] = fields["path"]
        elif kind == "finished":
            self.state.update(fields)
        elif kind == "error":
            self.state["error"] = fields["text"]
        if kind in {"status", "progress", "configured", "evaluation", "training_metrics", "early_stop",
                    "best", "saved", "finished", "error"}:
            self.state["updated_at"] = now
            write_json(self.folder / "status.json", self.state)
        self.emit(kind, **fields)
