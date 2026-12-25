"""Report decoding for old (split) and new (combined) SpaceMouse models."""
import struct, sys
sys.path.insert(0, ".")
from topopt.spacemouse import State, is_spacemouse
s = State()
assert s.feed([1, *struct.pack("<3h", 350, 0, -175)]) and s.t == [1, .5, 0]      # right + up
assert s.feed([2, *struct.pack("<3h", 0, 350, 0)]) and s.r == [0, 0, 1]
assert s.feed([1, *struct.pack("<6h", 0, 350, 0, 0, 0, 350)]) and s.t == [0, 0, 1] and s.r == [0, -1, 0]
assert s.feed([3, 2, 0]) and s.buttons == 2
assert not s.feed([]) and not s.feed([23, 80])
d = dict(vendor_id=0x256F, product_id=0xC635, usage_page=1, usage=8)
assert is_spacemouse(d) and not is_spacemouse({**d, "usage": 6}) and not is_spacemouse({**d, "vendor_id": 0x46D, "product_id": 0xC547})
print("ok")
