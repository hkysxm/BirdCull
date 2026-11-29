"""Compatibility entry module re-exporting BirdCull UI classes and main()."""
from .ui import STYLE, Settings, Viewer, Window, main

__all__ = ['STYLE', 'Settings', 'Viewer', 'Window', 'main']

if __name__ == '__main__':
    main()
