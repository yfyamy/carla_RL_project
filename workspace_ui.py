"""Tabbed CARLA workspace using the existing Studio and research panels."""

import tkinter as tk
from importlib import import_module
from tkinter import messagebox, ttk

from studio import BG, Studio


PANELS = (
    ("Model D Urban", "model_d_urban.monitor", "UrbanMonitor"),
    ("Model D Continuation", "model_d.phase2_monitor", "Phase2Monitor"),
    ("Model D Study", "model_d.monitor", "Monitor"),
    ("Model B", "model_b.ui.monitor", "Monitor"),
)


class Panel(tk.Frame):
    """Provide the window methods used by controllers in an embedded tab."""

    def title(self, _title):
        pass

    def geometry(self, _size):
        pass

    def minsize(self, _width, _height):
        pass

    def protocol(self, _name, _callback):
        # The workspace window owns its lifecycle.
        pass


class Workspace:
    def __init__(self, window):
        self.window = window
        self.pages = {}
        self.controllers = {}
        window.title("CARLA RL Studio")
        window.geometry("1360x920")
        window.minsize(1050, 760)
        self.notebook = ttk.Notebook(window)
        self.notebook.pack(fill="both", expand=True)
        main = Panel(self.notebook, bg=BG)
        self.notebook.add(main, text="Studio / DIO")
        self.studio_tab = str(main)
        self.studio = Studio(main, embedded=True, on_close=window.destroy)
        for title, module, controller in PANELS:
            page = Panel(self.notebook, bg=BG)
            self.notebook.add(page, text=title)
            self.pages[str(page)] = (page, module, controller)
        self.notebook.bind("<<NotebookTabChanged>>", self._open_panel)
        window.bind("<KeyPress>", self._pressed)
        window.bind("<KeyRelease>", self.studio._released)
        window.bind("<FocusOut>", self.studio._release_focus)
        window.protocol("WM_DELETE_WINDOW", self.close)

    def _pressed(self, event):
        if self.notebook.select() == self.studio_tab:
            self.studio._pressed(event)

    def _open_panel(self, _event=None):
        selected = self.notebook.select()
        if selected != self.studio_tab:
            self.studio._clear_keys()
        if selected not in self.pages or selected in self.controllers:
            return
        page, module, name = self.pages[selected]
        for child in page.winfo_children():
            child.destroy()
        try:
            factory = getattr(import_module(module), name)
            self.controllers[selected] = factory(page, embedded=True)
        except (ImportError, OSError, tk.TclError) as error:
            for child in page.winfo_children():
                child.destroy()
            ttk.Label(page, text=f"Could not open this panel. {error}\nSwitch away and back to retry.",
                      wraplength=900).pack(padx=20, pady=20)

    def close(self):
        # Urban workers log to disk. Existing study monitors read a live stdout pipe.
        for label, controller in self.controllers.items():
            if self.pages[label][1] == "model_d_urban.monitor":
                continue
            process = getattr(controller, "process", None)
            if process is not None and process.poll() is None:
                messagebox.showinfo("Research worker running", "Pause the active research run or wait for it to finish before closing.",
                                    parent=self.window)
                self.notebook.select(label)
                return
        self.studio._close()


def main():
    window = tk.Tk()
    Workspace(window)
    window.mainloop()


if __name__ == "__main__":
    main()
