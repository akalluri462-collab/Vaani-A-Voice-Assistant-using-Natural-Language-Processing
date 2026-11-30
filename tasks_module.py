"""
tasks_module.py
---------------
Timers, reminders, alarms, notes, to-do lists and the user's profile (name,
home city). Everything is saved in a small JSON file, so reminders, lists and
your name are still there after the app restarts.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

from modules.timeparse_module import format_duration

DEFAULT = {"profile": {}, "notes": [], "todos": {}, "reminders": [], "timers": [], "next_id": 1}


class TaskStore:
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.data = json.loads(json.dumps(DEFAULT))
        if self.path and self.path.exists():
            try:
                self.data.update(json.loads(self.path.read_text(encoding="utf-8")))
            except (ValueError, OSError):
                pass                                   # damaged file: start fresh

    def _save(self):
        if self.path:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
            except OSError:
                pass

    def _new_id(self):
        number = self.data["next_id"]
        self.data["next_id"] = number + 1
        return number

    # ------------------------------------------------------------- profile
    @property
    def profile(self):
        return self.data["profile"]

    def set_profile(self, key, value):
        self.data["profile"][key] = value
        self._save()

    # -------------------------------------------------------------- timers
    def add_timer(self, seconds, label="", now=None):
        now = now or datetime.now()
        timer = {"id": self._new_id(), "label": label, "seconds": int(seconds),
                 "end": (now + timedelta(seconds=seconds)).isoformat(), "announced": False}
        self.data["timers"].append(timer)
        self._save()
        return timer

    def active_timers(self, now=None):
        now = now or datetime.now()
        out = []
        for t in self.data["timers"]:
            end = datetime.fromisoformat(t["end"])
            if not t["announced"] and end > now:
                out.append({**t, "remaining": (end - now).total_seconds()})
        return sorted(out, key=lambda t: t["remaining"])

    def cancel_timers(self):
        active = [t for t in self.data["timers"] if not t["announced"]]
        for t in active:
            t["announced"] = True
        self._save()
        return len(active)

    # ----------------------------------------------------------- reminders
    def add_reminder(self, text, due):
        reminder = {"id": self._new_id(), "text": text, "due": due.isoformat(), "announced": False}
        self.data["reminders"].append(reminder)
        self._save()
        return reminder

    def active_reminders(self):
        items = [r for r in self.data["reminders"] if not r["announced"]]
        return sorted(items, key=lambda r: r["due"])

    def clear_reminders(self):
        count = len(self.active_reminders())
        for r in self.data["reminders"]:
            r["announced"] = True
        self._save()
        return count

    def collect_due(self, now=None):
        """Timers and reminders that just finished: [('timer'|'reminder', text)].
        Each one is returned only once."""
        now = now or datetime.now()
        events = []
        for t in self.data["timers"]:
            if not t["announced"] and datetime.fromisoformat(t["end"]) <= now:
                t["announced"] = True
                events.append(("timer", t["label"] or format_duration(t["seconds"])))
        for r in self.data["reminders"]:
            if not r["announced"] and datetime.fromisoformat(r["due"]) <= now:
                r["announced"] = True
                events.append(("reminder", r["text"]))
        if events:
            self._save()
        return events

    # --------------------------------------------------------------- notes
    def add_note(self, text):
        note = {"id": self._new_id(), "text": text, "time": datetime.now().isoformat(timespec="minutes")}
        self.data["notes"].append(note)
        self._save()
        return note

    def notes(self):
        return list(self.data["notes"])

    def clear_notes(self):
        count = len(self.data["notes"])
        self.data["notes"] = []
        self._save()
        return count

    # --------------------------------------------------------------- lists
    def add_todo(self, item, list_name="to-do"):
        self.data["todos"].setdefault(list_name, []).append(item)
        self._save()

    def todos(self, list_name="to-do"):
        return list(self.data["todos"].get(list_name, []))

    def clear_todos(self, list_name="to-do"):
        count = len(self.data["todos"].get(list_name, []))
        self.data["todos"][list_name] = []
        self._save()
        return count
