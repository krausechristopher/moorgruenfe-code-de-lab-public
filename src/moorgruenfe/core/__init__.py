"""core — generic, sensor-agnostic primitives (spatial extent, scene caching, STAC)."""
from .extent import Extent
from .scene_cache import RawScene, gather_and_cache, clear_cache
