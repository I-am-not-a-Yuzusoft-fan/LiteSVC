"""Native file selection on the desktop that runs the server."""

from pathlib import Path
import sys
import tkinter as tk
from tkinter import filedialog

if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    base = Path(__file__).resolve().parents[3]
    if sys.argv[1] == "folder":
        value = filedialog.askdirectory(
            parent=root, initialdir=base / "characters", mustexist=True
        )
    else:
        value = filedialog.askopenfilename(
            parent=root,
            initialdir=base / "music",
            filetypes=[("歌词", "*.lrc *.txt *.lab")]
            if sys.argv[1] == "lyrics"
            else [("音频", "*.mp3 *.wav *.ogg *.flac")],
        )
    print(value)
    root.destroy()
