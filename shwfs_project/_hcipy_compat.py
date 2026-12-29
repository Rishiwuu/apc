"""
Compatibility shim for hcipy 0.7.0.
Monkeypatches hp.Grid.__hash__ to avoid passing str to xxhash.update() in Python 3.12+.
"""

import hcipy as hp
import xxhash

# Store the original __hash__ method just in case
_original_grid_hash = hp.Grid.__hash__

def patched_hash(self):
    h = xxhash.xxh64()
    
    # In python 3.12+, self._coordinate_system is a string, but xxhash.update()
    # requires a bytes-like object.
    coord_sys = self._coordinate_system
    if isinstance(coord_sys, str):
        coord_sys = coord_sys.encode('utf-8')
    h.update(coord_sys)

    if self.is_regular:
        h.update(self.delta)
        h.update(self.dims)
        h.update(self.zero)
    elif self.is_separated:
        for s in self.separated_coords:
            h.update(s)
    else:
        for s in self.coords:
            h.update(s)

    return h.intdigest()

# Apply the monkeypatch
hp.Grid.__hash__ = patched_hash
print("[_hcipy_compat] Successfully patched hcipy.Grid.__hash__")
